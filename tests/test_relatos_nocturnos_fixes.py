"""Tests unitarios para los 4 fixes de auditoría en `Relatos Nocturnos`:
1. Aislamiento de prompts (cero fugas históricas/enciclopédicas) y coherencia geográfica/léxica.
2. QA determinista pre-TTS para fugas documentales y errores gramaticales (`durante de`, `me devolvía al reflejo`).
3. Pausas TTS fluidas intra-párrafo (~0.35–0.52s) y pausas largas solo en cambios de escena + lecho ambiental reactivo.
4. Progresión visual nocturna entre escenas en `render_relatos_atmosphere_plate`.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.audio_master import (
    resolve_scene_ambient_bed,
    resolve_scene_pause_ms,
    segment_narration_for_pauses,
)
from src.models import Scene, ScriptDocument
from src.script_guards import (
    DeterministicQAGateError,
    detect_relatos_documentary_leak,
    detect_spanish_grammar_typos,
    enforce_script_qa_gate,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config
from src.visual_scenes import render_relatos_atmosphere_plate

PROMPTS_DIR = Path("prompts")


def test_relatos_nocturnos_prompts_are_isolated_from_historical_grounding() -> None:
    """Los prompts y la directiva oral de `relatos_nocturnos` no deben inyectar instrucciones documentales/históricas."""
    stage_script = importlib.import_module("src.stages.01_script")

    # 1) `_MODE_PROMPT_MAP` mapea 01f, 01i y 01m a plantillas dedicadas de relatos_nocturnos
    assert (
        stage_script._resolve_mode_prompt(PROMPTS_DIR, stage_script.PROMPT_SCRIPT_PREFLIGHT_QA, "relatos_nocturnos")
        == stage_script.PROMPT_SCRIPT_PREFLIGHT_QA_RELATOS_NOCTURNOS
    )
    assert (
        stage_script._resolve_mode_prompt(PROMPTS_DIR, stage_script.PROMPT_EXPAND_SHORT_SCENE, "relatos_nocturnos")
        == stage_script.PROMPT_EXPAND_SHORT_SCENE_RELATOS_NOCTURNOS
    )
    assert (
        stage_script._resolve_mode_prompt(PROMPTS_DIR, stage_script.PROMPT_REPAIR_SCENE_QA, "relatos_nocturnos")
        == stage_script.PROMPT_REPAIR_SCENE_QA_RELATOS_NOCTURNOS
    )

    # 2) Directiva oral específica de relatos_nocturnos sin fechas históricas ni Story Bible
    directive = stage_script._build_spanish_oral_style_directive(
        "es",
        channel_mode="relatos_nocturnos",
        prompts_dir=PROMPTS_DIR,
    )
    assert directive
    for forbidden in ("1250 a. C.", "siglo XIII a. C.", "1 de diciembre de 1948", "Story Bible", "tarjetas visuales"):
        assert forbidden not in directive

    # 3) Ningún prompt dedicado de relatos_nocturnos contiene instrucciones de grounding histórico
    relatos_prompts = (
        PROMPTS_DIR / "es" / "oral_style_directive_relatos_nocturnos.md",
        PROMPTS_DIR / "01_fact_check_relatos_nocturnos.md",
        PROMPTS_DIR / "01a_outline_relatos_nocturnos.md",
        PROMPTS_DIR / "01b_block_writer_relatos_nocturnos.md",
        PROMPTS_DIR / "01c_script_qa_relatos_nocturnos.md",
        PROMPTS_DIR / "01f_script_preflight_qa_relatos_nocturnos.md",
        PROMPTS_DIR / "01i_expand_short_scene_relatos_nocturnos.md",
        PROMPTS_DIR / "01m_repair_scene_qa_relatos_nocturnos.md",
    )
    for p_path in relatos_prompts:
        content = p_path.read_text(encoding="utf-8")
        for forbidden in ("1250 a. C.", "siglo XIII a. C.", "STORY BIBLE BLOQUEADA", "detalles históricos verificables"):
            assert forbidden not in content, f"Fuga histórica '{forbidden}' encontrada en {p_path}"


def test_relatos_nocturnos_qa_detects_documentary_leaks_and_grammar_typos() -> None:
    """El QA determinista bloquea fugas enciclopédicas/coloniales y errores gramaticales en `relatos_nocturnos`."""
    cfg, _ = load_channel_config(Path("channels/relatos_nocturnos_es.yaml"))

    poisoned_text = (
        "Caminé por el sendero oscuro durante de diez minutos mientras el vidrio me devolvía al reflejo. "
        "El venado rojo es particularmente abundante en la región desde la época colonial del siglo XVI, "
        "cuando los perros guardianes del hato cuidaban las fincas."
    )
    leaks = detect_relatos_documentary_leak(poisoned_text)
    assert any("siglo xvi" in item.lower() for item in leaks), leaks
    assert any("época colonial" in item.lower() for item in leaks), leaks
    assert any("abundante en la región" in item.lower() for item in leaks), leaks

    typos = detect_spanish_grammar_typos(poisoned_text)
    assert any("durante de" in item.lower() for item in typos), typos
    assert any("me devolvía al reflejo" in item.lower() for item in typos), typos

    bad_script = ScriptDocument(
        job_id="20261230_910",
        channel_id=cfg.channel_id,
        title="El sendero del monte cerrado",
        language="es",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="La entrada al monte",
                narration_text=poisoned_text,
                visual_prompt="Dark misty forest trail at night",
                mood="eerie",
                pause_after_ms=900,
            )
        ],
    )
    report = run_script_console_qa_gate(bad_script, channel_cfg=cfg)
    err_cats = {f.category for f in report.errors}
    assert "relatos_documentary_leak" in err_cats
    assert "spanish_grammar_typo" in err_cats
    with pytest.raises(DeterministicQAGateError):
        enforce_script_qa_gate("20261230_910", report, stage_label="QA GATE PRE-TTS")

    # Prosa atmosférica limpia en pasado sin fugas ni typos debe aprobar sin errores de estas categorías
    clean_text = (
        "Caminé por el sendero angosto durante diez minutos mientras el viento movía las hojas secas del monte. "
        "El vidrio húmedo me devolvía el reflejo pálido de mi linterna y un silencio espeso cubría la ruta."
    )
    assert detect_relatos_documentary_leak(clean_text) == []
    assert detect_spanish_grammar_typos(clean_text) == []


def test_relatos_nocturnos_tts_pauses_and_reactive_ambient_bed() -> None:
    """Verifica pausas intra-párrafo ~0.35–0.52s, pausas largas solo entre escenas y cama ambiental reactiva."""
    cfg, _ = load_channel_config(Path("channels/relatos_nocturnos_es.yaml"))
    assert tuple(cfg.tts.sentence_pause_ms_range or ()) == (350, 520)
    assert tuple(cfg.tts.paragraph_pause_ms_range or ()) == (650, 900)
    assert tuple(cfg.tts.scene_pause_ms_range or ()) == (900, 1250)
    assert cfg.audio.ambient_bed_track in {"auto", "relatos_nocturnos"}

    text = (
        "Apagué el motor de la camioneta al borde del monte cerrado. "
        "La neblina cubría la ruta solitaria frente a los faros apagados. "
        "¿Alguien acababa de cruzar entre los árboles?\n\n"
        "Abrí la puerta despacio y escuché el crujido de las hojas secas."
    )
    segments = segment_narration_for_pauses(
        text,
        pacing_profile=cfg.tts.pacing_profile,
        sentence_pause_ms_range=tuple(cfg.tts.sentence_pause_ms_range),
        paragraph_pause_ms_range=tuple(cfg.tts.paragraph_pause_ms_range),
        seed_key="relatos_test",
    )
    # 4 oraciones -> 3 pausas internas + 0 al final
    assert len(segments) == 4
    # Oraciones 1 y 2 dentro del mismo párrafo: entre 350 y 520 ms (nunca 1.5-2.0s)
    assert 350 <= segments[0][1] <= 520
    assert 350 <= segments[1][1] <= 520
    # Salto de párrafo después de oración 3: 650–900 ms
    assert 650 <= segments[2][1] <= 900
    assert segments[3][1] == 0

    # Pausa entre escenas: 900–1250 ms
    sc1 = Scene(scene_id=1, narration_text="Escena uno.", visual_prompt="Night forest", mood="eerie", pause_after_ms=600)
    sc2 = Scene(scene_id=2, narration_text="Escena dos.", visual_prompt="Night road", mood="eerie", pause_after_ms=600)
    scene_pause = resolve_scene_pause_ms(
        sc1,
        is_last=False,
        next_scene=sc2,
        pacing_profile=cfg.tts.pacing_profile,
        scene_pause_ms_range=tuple(cfg.tts.scene_pause_ms_range),
    )
    assert 900 <= scene_pause <= 1250

    # Cama ambiental reactiva en español
    assert resolve_scene_ambient_bed("auto", text_hint="Monte cerrado en otoño, ruta solitaria") == "wind"
    assert resolve_scene_ambient_bed("auto", text_hint="Tormenta con lluvia intensa en la madrugada") == "rain"
    assert resolve_scene_ambient_bed("auto", text_hint="Estación de tren abandonada a las 3:17 AM") == "hum"


def test_relatos_atmosphere_plate_progresses_visually_across_scenes(tmp_path: Path) -> None:
    """Escenas consecutivas en `render_relatos_atmosphere_plate` deben variar visiblemente (paleta, luz y silueta)."""
    texts = (
        "Caminé por el monte cerrado bajo el viento frío de otoño.",
        "La camioneta avanzaba despacio por la ruta solitaria iluminada por los faros.",
        "A lo lejos distinguí una cabaña oscura con una única ventana iluminada.",
        "El tren se detuvo en la estación vacía envuelta en niebla.",
    )
    arrays: list[np.ndarray] = []
    for idx, txt in enumerate(texts):
        out = render_relatos_atmosphere_plate(
            tmp_path / f"plate_{idx}.png",
            scene_index=idx,
            theme="forest",
            scene_text=txt,
            width=640,
            height=360,
        )
        assert out.is_file()
        arrays.append(np.asarray(Image.open(out).convert("RGB"), dtype=np.float32))

    # Cada par consecutivo debe mostrar variación real de luminancia/color/silueta (no fondo congelado)
    for i in range(len(arrays) - 1):
        mean_diff = float(np.mean(np.abs(arrays[i] - arrays[i + 1])))
        assert mean_diff > 2.5, f"Escenas {i} y {i + 1} demasiado parecidas (mean_diff={mean_diff:.2f})"
