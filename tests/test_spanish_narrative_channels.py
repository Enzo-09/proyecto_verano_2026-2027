"""Tests de validación para los canales narrativos en español (`relatos_nocturnos_es` y `confesiones_venganza_es`)."""

from __future__ import annotations

import importlib
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.models import GeneratedBlockRecord
from src.providers.tts import TTSSynthesisResult, get_curated_tts_voices
from src.script_guards import validate_script_for_audio
from src.utils import load_channel_config
from src.visual_scenes import validate_visual_template_for_channel
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"

stage_script = importlib.import_module("src.stages.01_script")


def test_spanish_narrative_channels_validate_against_channel_config_and_preserve_legacy() -> None:
    relatos, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")
    assert relatos.channel_id == "relatos_nocturnos_es"
    assert relatos.name == "Relatos Nocturnos"
    assert relatos.language == "es"
    assert relatos.niche == "relatos_nocturnos_misterio"
    assert relatos.channel_mode == "relatos_nocturnos"
    assert relatos.source.type == "original"
    assert relatos.source.min_words == 3000
    assert relatos.source.min_score == 0
    assert relatos.llm.provider == "openai"
    assert relatos.llm.model is None
    assert relatos.llm.temperature == pytest.approx(0.75)
    assert relatos.llm.max_tokens == 4800
    assert relatos.tts.provider == "edge"
    assert relatos.tts.voice == "es-MX-JorgeNeural"
    assert relatos.tts.speed == pytest.approx(0.88)
    assert relatos.tts.pitch == "-4Hz"
    assert relatos.tts.voice_rotation == "fixed"
    assert relatos.visual.mode == "atmosphere"
    assert relatos.visual.resolution == "1920x1080"
    assert relatos.visual.fps == 30
    assert (REPO_ROOT / relatos.packaging.thumbnail_template).is_file()

    confesiones, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert confesiones.channel_id == "confesiones_venganza_es"
    assert confesiones.name == "Confesiones de Venganza"
    assert confesiones.language == "es"
    assert confesiones.niche == "confesiones_venganza_reddit"
    assert confesiones.channel_mode == "confesiones_venganza"
    assert confesiones.source.type == "original"
    assert confesiones.source.min_words == 2200
    assert confesiones.source.min_score == 0
    assert confesiones.llm.provider == "openai"
    assert confesiones.llm.model is None
    assert confesiones.llm.temperature == pytest.approx(0.78)
    assert confesiones.llm.max_tokens == 4200
    assert confesiones.tts.provider == "edge"
    assert confesiones.tts.voice == "es-CO-GonzaloNeural"
    assert confesiones.tts.speed == pytest.approx(1.02)
    assert confesiones.tts.voice_rotation == "fixed"
    assert confesiones.visual.mode == "atmosphere"
    assert confesiones.visual.resolution == "1920x1080"
    assert confesiones.visual.fps == 30
    assert (REPO_ROOT / confesiones.packaging.thumbnail_template).is_file()

    # Legacy intactos
    misterio, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")
    demo, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    assert misterio.channel_id == "misterio_es"
    assert demo.channel_id == "demo_en"


def test_mode_prompts_and_visual_registry_resolve_for_both_spanish_modes() -> None:
    for mode in ("relatos_nocturnos", "confesiones_venganza"):
        for base in (
            stage_script.PROMPT_FACT_CHECK,
            stage_script.PROMPT_OUTLINE,
            stage_script.PROMPT_BLOCK_WRITER,
            stage_script.PROMPT_SCRIPT_QA,
        ):
            resolved = stage_script._resolve_mode_prompt(PROMPTS_DIR, base, mode)
            assert mode in resolved
            assert (PROMPTS_DIR / resolved).is_file()

        validate_visual_template_for_channel(mode, "archival_landscape")


def test_perspective_qa_allows_first_person_and_listener_address_for_spanish_narrative_modes() -> None:
    confession_scene = (
        "Yo trabajé cinco años para ese jefe sin faltar un solo día, pero cuando me robó el ascenso "
        "frente a toda la oficina, decidí no gritar. Si alguna vez te subestimaron, vas a entender "
        "exactamente por qué guardé cada correo y cada contrato antes de presentar mi renuncia."
    )
    nocturnal_scene = (
        "Yo manejaba solo por la ruta cubierta de niebla bajo la luna llena cuando la radio se cortó. "
        "¿Alguna vez sentiste que alguien caminaba detrás de tu auto en mitad de la noche?"
    )

    assert validate_script_for_audio([confession_scene], channel_mode="confesiones_venganza") == []
    assert validate_script_for_audio([nocturnal_scene], channel_mode="relatos_nocturnos") == []

    for mode, text in (
        ("confesiones_venganza", confession_scene),
        ("relatos_nocturnos", nocturnal_scene),
    ):
        block = GeneratedBlockRecord(
            block_index=1,
            title="Inicio",
            purpose="hook_paradox",
            narration_text=text,
            updated_rolling_summary="Inicio del relato.",
            updated_active_props_and_setting="Oficina de noche.",
        )
        issues = stage_script.run_deterministic_qa([block], channel_mode=mode)
        assert issues == []


def test_curated_edge_spanish_voices_listed_and_previewable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected_voices = {
        "es-MX-JorgeNeural",
        "es-MX-DaliaNeural",
        "es-CO-GonzaloNeural",
        "es-ES-AlvaroNeural",
        "es-AR-TomasNeural",
    }
    curated_ids = {v["id"] for v in get_curated_tts_voices(provider="edge", language="es")}
    assert expected_voices.issubset(curated_ids)

    class _FakePreviewTTS:
        def synthesize(
            self,
            text: str,
            voice: str,
            output_path: Path,
            **_: object,
        ) -> TTSSynthesisResult:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return TTSSynthesisResult(
                output_wav=out,
                duration_ms=1200,
                cost_usd=0.0,
            )

    monkeypatch.setattr("src.web.api.build_tts_provider", lambda *args, **kwargs: _FakePreviewTTS())

    app = create_app(
        runs_dir=tmp_path / "runs",
        db_path=tmp_path / "app.db",
        channels_dir=REPO_ROOT / "channels",
        assets_dir=REPO_ROOT / "assets",
        templates_dir=REPO_ROOT / "templates",
        prompts_dir=PROMPTS_DIR,
        voice_preview_cache_dir=tmp_path / "previews",
        queues_dir=tmp_path / "queues",
    )
    with TestClient(app) as client:
        voices_resp = client.get("/api/tts/voices", params={"provider": "edge", "language": "es"})
        assert voices_resp.status_code == 200
        api_voice_ids = {v["id"] for v in voices_resp.json()["voices"]}
        assert expected_voices.issubset(api_voice_ids)

        for voice_id in sorted(expected_voices):
            preview_resp = client.post(
                "/api/tts/preview",
                json={
                    "provider": "edge",
                    "voice": voice_id,
                    "language": "es",
                    "speed": 1.0,
                },
            )
            assert preview_resp.status_code == 200, f"Preview failed for {voice_id}: {preview_resp.text}"
            data = preview_resp.json()
            assert data["url"].startswith("/api/tts/preview/")
            audio_resp = client.get(data["url"])
            assert audio_resp.status_code == 200
            assert len(audio_resp.content) > 0


# ---------------------------------------------------------------------------
# Tests de estilo oral, QA gates y léxico TTS para canales en español
# ---------------------------------------------------------------------------


def test_spanish_channels_yaml_load_banned_cliches_names_and_thresholds() -> None:
    """Valida carga de los 3 YAML en español (`misterio_es`, `relatos_nocturnos_es`, `confesiones_venganza_es`)."""
    expected_thresholds = {
        "misterio_es.yaml": 0.60,
        "relatos_nocturnos_es.yaml": 0.45,
        "confesiones_venganza_es.yaml": 0.60,
    }
    required_cliches = {
        "en el corazón de",
        "un escalofriante recordatorio",
        "un testimonio silencioso",
        "sumergirse en el tapiz de",
        "el velo del misterio",
        "bálsamo para el alma",
        "abrazo acogedor",
        "un enigma envuelto en un misterio",
    }
    required_names = {"Elena Vásquez", "Dr. Vance", "Mateo Vance", "Elías"}

    for filename, expected_ratio in expected_thresholds.items():
        cfg, _ = load_channel_config(REPO_ROOT / "channels" / filename)
        assert cfg.language == "es"
        assert cfg.script.max_same_starter_ratio == pytest.approx(expected_ratio)
        cliches_lower = {c.lower() for c in cfg.script.banned_cliches}
        assert required_cliches.issubset(cliches_lower), f"Faltan clichés ES en {filename}"
        assert required_names.issubset(set(cfg.script.banned_names)), f"Faltan nombres ES en {filename}"


def test_spanish_oral_style_directive_injected_only_when_language_is_es() -> None:
    """Verifica que `_render_prompt` inyecte directivas de español oral y ritmo TTS cuando `language == 'es'`."""
    es_prompt = stage_script._render_prompt(
        PROMPTS_DIR,
        stage_script.PROMPT_BLOCK_WRITER_ARCHIVE,
        language="es",
        channel_name="Archivos del Umbral",
        channel_mode="archive_documentary",
        block_index=1,
        total_blocks=4,
    )
    assert "DIRECTIVA OBLIGATORIA DE ESPAÑOL ORAL NATURAL" in es_prompt
    assert "en el corazón de" in es_prompt
    assert "RITMO DE PUNTUACIÓN PARA TTS EN ESPAÑOL" in es_prompt

    en_prompt = stage_script._render_prompt(
        PROMPTS_DIR,
        stage_script.PROMPT_BLOCK_WRITER_ARCHIVE,
        language="en",
        channel_name="Uncharted Archive",
        channel_mode="archive_documentary",
        block_index=1,
        total_blocks=4,
    )
    assert "DIRECTIVA OBLIGATORIA DE ESPAÑOL ORAL NATURAL" not in en_prompt


def test_spanish_qa_gates_detect_cliches_names_meta_leaks_and_starter_monotony() -> None:
    """Valida `banned_cliche`, `banned_llm_name`, `meta_leak` y `starter_monotony` sobre textos en español."""
    from src.models import Scene, ScriptDocument
    from src.script_guards import (
        detect_configurable_banned_cliches,
        detect_configurable_banned_names,
        detect_meta_leaks,
        detect_same_starter_monotony,
        run_script_console_qa_gate,
    )

    misterio_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")
    relatos_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")

    # 1) banned_cliche + banned_llm_name en español
    cliche_text = (
        "En el corazón de los Andes, Elena Vásquez y el Dr. Vance hallaron un testimonio silencioso "
        "que parecía un enigma envuelto en un misterio. Mateo Vance y Elías describieron la niebla "
        "como un bálsamo para el alma bajo el velo del misterio."
    )
    cliche_hits = [h.lower() for h in detect_configurable_banned_cliches(cliche_text, extra_cliches=misterio_cfg.script.banned_cliches)]
    assert "en el corazón de" in cliche_hits
    assert "un testimonio silencioso" in cliche_hits
    assert "un enigma envuelto en un misterio" in cliche_hits
    assert "bálsamo para el alma" in cliche_hits
    assert "el velo del misterio" in cliche_hits

    name_hits = detect_configurable_banned_names(cliche_text, extra_names=misterio_cfg.script.banned_names)
    assert "Elena Vásquez" in name_hits
    assert "Dr. Vance" in name_hits
    assert "Mateo Vance" in name_hits
    assert "Elías" in name_hits

    # 2) meta_leak en español
    meta_text = (
        "El narrador está sentado junto a la ventana. La hora es medianoche y el clima es frío. "
        "Escena 3 comienza cuando la cámara recorre el pasillo oscuro. Acotación: pausa larga."
    )
    meta_hits = [h.lower() for h in detect_meta_leaks(meta_text)]
    assert any("el narrador está" in h for h in meta_hits)
    assert any("la hora es" in h for h in meta_hits)
    assert any("el clima es" in h for h in meta_hits)
    assert any("escena 3" in h for h in meta_hits)
    assert any("la cámara" in h for h in meta_hits)
    assert any("acotación" in h for h in meta_hits)

    # 3) starter_monotony en español: artículos sueltos (`Los`, `El`, `La`, `En`) con sustantivos distintos
    #    NO deben disparar falsos positivos cuando `language="es"`; sí disparan bigramas/trigramas repetidos.
    es_natural_articles = (
        "Los vecinos escucharon un golpe seco en el portón. "
        "Los relojes del pueblo marcaron las dos en punto. "
        "Los perros dejaron de ladrar frente a la plaza. "
        "Los faroles parpadearon bajo la llovizna fría. "
        "Los cuadernos de guardia quedaron abiertos sobre la mesa. "
        "Nadie encontró huellas frescas junto al muro de piedra. "
        "Horas después, un guardia revisó las llaves del depósito. "
        "Afuera, la neblina cubría el camino hacia el puente. "
        "Dentro de la comisaría, el teléfono sonó sin respuesta. "
        "Aquella madrugada cambió para siempre la rutina del valle."
    )
    assert detect_same_starter_monotony(es_natural_articles, max_ratio=0.45, min_count=4, language="es") == []

    es_repetitive_bigram_50_pct = (
        "El investigador revisó las puertas del depósito principal. "
        "El investigador anotó la hora exacta en su libreta. "
        "El investigador comparó las huellas junto al muro norte. "
        "El investigador fotografió los sellos rotos de la caja. "
        "El investigador cerró el informe antes del amanecer. "
        "Nadie encontró huellas frescas junto al muro de piedra. "
        "Horas después, un guardia revisó las llaves del depósito. "
        "Afuera, la neblina cubría el camino hacia el puente. "
        "Dentro de la comisaría, el teléfono sonó sin respuesta. "
        "Aquella madrugada cambió para siempre la rutina del valle."
    )
    assert detect_same_starter_monotony(es_repetitive_bigram_50_pct, max_ratio=0.45, min_count=4, language="es")
    assert detect_same_starter_monotony(
        "En el año 1947 llegó el telegrama. En el año 1948 salió la nota. En el año 1950 cerraron el expediente. En el año 1952 publicaron el informe. Nadie respondió.",
        max_ratio=0.45,
        min_count=4,
        language="es",
    )

    doc_report = run_script_console_qa_gate(
        ScriptDocument(
            job_id="es_doc_qa",
            channel_id=misterio_cfg.channel_id,
            title="El expediente del valle",
            language="es",
            target_duration_sec=120,
            scenes=[Scene(scene_id=1, narration_text=es_repetitive_bigram_50_pct, visual_prompt="Valle", mood="mysterious")],
        ),
        channel_cfg=misterio_cfg,
    )
    # 50% en documental ES es WARNING no bloqueante
    assert [e for e in doc_report.errors if e.category == "starter_monotony"] == []
    assert [w for w in doc_report.warnings if w.category == "starter_monotony"]

    nocturno_report = run_script_console_qa_gate(
        ScriptDocument(
            job_id="es_nocturno_qa",
            channel_id=relatos_cfg.channel_id,
            title="La madrugada del valle",
            language="es",
            target_duration_sec=120,
            scenes=[Scene(scene_id=1, narration_text=es_repetitive_bigram_50_pct, visual_prompt="Valle", mood="calm")],
        ),
        channel_cfg=relatos_cfg,
    )
    # 50% en relatos_nocturnos_es es ERROR bloqueante (> 0.45)
    assert [e for e in nocturno_report.errors if e.category == "starter_monotony"]


def test_spanish_pronunciation_lexicon_applies_pre_tts_and_keeps_subtitles_clean(tmp_path: Path) -> None:
    """Confirma soporte `es` en `pronunciation_lexicon.json` para Kokoro/TTS preservando ortografía en subtítulos."""
    from src.models import Scene, ScriptDocument, TimestampsDocument, WordTimestamp
    from src.providers.tts import KokoroTTSProvider
    from src.subtitles import align_timestamps_with_script, compile_srt_captions
    from src.tts_text_normalizer import load_pronunciation_lexicon, normalize_text_for_tts

    es_lex = load_pronunciation_lexicon("es", lexicon_path=REPO_ROOT / "config" / "pronunciation_lexicon.json")
    assert es_lex["FBI"] == "Efe Be I"
    assert es_lex["Dyatlov"] == "Diát-lof"
    assert es_lex["WiFi"] == "Guai-fai"

    # Kokoro local con language="es" debe resolver la sección "es" del lexicón
    kokoro_es = KokoroTTSProvider(language="es")
    resolved = kokoro_es._resolve_pronunciation_overrides()
    assert resolved.get("FBI") == "Efe Be I"
    assert resolved.get("Dyatlov") == "Diát-lof"

    original_text = "El FBI revisó el expediente Dyatlov sin señal WiFi."
    tts_text = normalize_text_for_tts(original_text, language="es", phonetic_lexicon=resolved)
    assert "efe be i" in tts_text.lower()
    assert "Diát-lof" in tts_text
    assert "Guai-fai" in tts_text

    # Los subtítulos mantienen la ortografía original correcta del guion
    script = ScriptDocument(
        job_id="es_lex_sub",
        channel_id="misterio_es",
        title="Expediente Dyatlov",
        language="es",
        target_duration_sec=10,
        scenes=[Scene(scene_id=1, narration_text=original_text, visual_prompt="Archivo", mood="mysterious")],
    )
    words = [
        WordTimestamp(word=w, start_ms=i * 300, end_ms=(i + 1) * 300, probability=0.99)
        for i, w in enumerate(original_text.split())
    ]
    ts = TimestampsDocument(language="es", words=words)
    aligned = align_timestamps_with_script(ts, script)
    srt_path = tmp_path / "es_subtitles.srt"
    compile_srt_captions(aligned, srt_path)
    srt = srt_path.read_text(encoding="utf-8")
    assert "FBI" in srt
    assert "Dyatlov" in srt
    assert "WiFi" in srt
    assert "Diát-lof" not in srt

