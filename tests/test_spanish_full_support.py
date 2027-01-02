"""Tests integrales de soporte nativo de idioma `es` (prompts, WPM/target_words, Story Bible y QA determinista)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.models import (
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.script_guards import (
    BANNED_CLICHES_BY_LANG,
    BANNED_OPENINGS_BY_LANG,
    STARTER_MONOTONY_STOPWORDS_BY_LANG,
    detect_banned_openings,
    detect_configurable_banned_cliches,
    detect_english_token_leakage_in_spanish,
    detect_same_starter_monotony,
    detect_story_bible_english_leakage,
    format_signed_year,
    format_signed_year_range,
    normalize_story_bible_outline,
    run_script_console_qa_gate,
    validate_story_bible_outline,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


def test_spanish_channel_yamls_define_calibrated_wpm_target_words_and_calques() -> None:
    """Los canales ES definen `language: es`, `wpm`, `target_words` y calcos prohibidos."""
    required_calques = {
        "en lo que ahora llamamos",
        "evidencia convincente",
        "tejiendo un tapiz",
        "en última instancia",
    }
    for filename in ("misterio_es.yaml", "relatos_nocturnos_es.yaml", "confesiones_venganza_es.yaml"):
        cfg, _ = load_channel_config(REPO_ROOT / "channels" / filename)
        assert cfg.language == "es"
        assert cfg.script.wpm is not None and 110.0 <= cfg.script.wpm <= 148.0
        assert cfg.script.target_words is not None
        assert cfg.script.min_words is not None and cfg.script.max_words is not None
        assert cfg.script.min_words <= cfg.script.target_words <= cfg.script.max_words
        cliches_lower = {c.lower() for c in cfg.script.banned_cliches}
        assert required_calques.issubset(cliches_lower)

        # `_compute_original_targets` respeta `script.target_words` y `script.wpm`
        tw, _, dur = stage_script._compute_original_targets(cfg, test_mode=False)
        assert tw == cfg.script.target_words
        assert dur == cfg.script.target_duration_sec
        assert stage_script._resolve_channel_words_per_second(cfg) == pytest.approx(cfg.script.wpm / 60.0)

        # `--test-mode` sigue produciendo ventana corta de 30–45s
        tw_test, num_blocks_test, dur_test = stage_script._compute_original_targets(cfg, test_mode=True)
        assert num_blocks_test == 1
        assert 30 <= dur_test <= 45
        assert 70 <= tw_test <= 105


def test_language_es_propagates_to_all_prompt_stages_with_native_spanish_rules() -> None:
    """`language='es'` resuelve plantillas nativas en `prompts/es/` para topic, story_bible, script, visual_plan y metadata."""
    # topic / fact_sheet
    fact_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_FACT_CHECK, "archive_documentary", language="es"
    )
    assert fact_file == "es/01_fact_sheet_archive.md"

    # story_bible / outline
    outline_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_OUTLINE, "archive_documentary", language="es"
    )
    assert outline_file == "es/01a_outline_archive.md"
    outline_text = (PROMPTS_DIR / outline_file).read_text(encoding="utf-8")
    assert "1250 a. C." in outline_text
    assert "siglo XIII a. C." in outline_text
    assert "en lo que ahora llamamos" in outline_text
    assert "evidencia convincente" in outline_text
    assert "tejiendo un tapiz" in outline_text
    assert "en última instancia" in outline_text

    # script / block_writer + preflight + expand + repair + visual_plan metadata
    for base_prompt in (
        stage_script.PROMPT_SCRIPT_PREFLIGHT_QA,
        stage_script.PROMPT_EXPAND_SHORT_SCENE,
        stage_script.PROMPT_REPAIR_SCENE_QA,
        stage_script.PROMPT_REPAIR_VISUAL_METADATA_ONLY,
    ):
        rendered_es = stage_script._render_prompt(
            PROMPTS_DIR,
            base_prompt,
            language="es",
            channel_name="Archivos del Umbral",
            channel_mode="archive_documentary",
            scene_id=1,
            total_scenes=4,
        )
        assert "1250 a. C." in rendered_es
        assert "BC" in rendered_es  # mencionado como prohibido

    # package_metadata
    pkg_es = (PROMPTS_DIR / "es" / "04_package_metadata.md").read_text(encoding="utf-8")
    assert "1250 a. c." in pkg_es.lower()
    assert "español neutro latinoamericano" in pkg_es


def test_separated_en_es_cliches_openings_and_spanish_starter_monotony() -> None:
    """Listas separadas `en`/`es` para clichés, aperturas y stopwords; `es` evalúa bigramas/trigramas."""
    assert set(BANNED_CLICHES_BY_LANG) == {"en", "es"}
    assert set(BANNED_OPENINGS_BY_LANG) == {"en", "es"}
    assert set(STARTER_MONOTONY_STOPWORDS_BY_LANG) == {"en", "es"}

    # Clichés y calcos robóticos en español
    calque_sample = (
        "En lo que ahora llamamos Anatolia, surgió evidencia convincente "
        "tejiendo un tapiz que, en última instancia, transformó la región."
    )
    hits_es = [h.lower() for h in detect_configurable_banned_cliches(calque_sample, language="es")]
    assert "en lo que ahora llamamos" in hits_es
    assert "evidencia convincente" in hits_es
    assert "tejiendo un tapiz" in hits_es
    assert "en última instancia" in hits_es
    # Con language="en" no debe disparar la lista española
    assert detect_configurable_banned_cliches(calque_sample, language="en") == []

    # Aperturas prohibidas por idioma
    assert detect_banned_openings("Corría el año 1912 cuando zarpó el barco.", language="es")
    assert detect_banned_openings("En lo que ahora llamamos Grecia, la flota partió.", language="es")
    assert detect_banned_openings("The year was 1912 when the ship sailed.", language="en")
    assert detect_banned_openings("The year was 1912 when the ship sailed.", language="es") == []

    # starter_monotony en español: artículos/preposiciones sueltos NO dan falso positivo
    natural_es = (
        "El puerto amaneció cubierto de niebla espesa. "
        "El capitán revisó el cuaderno de bitácora antes de zarpar. "
        "El muelle quedó vacío tras la partida del vapor. "
        "El viento del sur empujó la marea hacia la costa. "
        "El faro permaneció encendido hasta el mediodía. "
        "La tripulación guardó silencio durante la maniobra. "
        "En la cubierta superior, dos marineros aseguraron las cuerdas."
    )
    assert detect_same_starter_monotony(natural_es, max_ratio=0.45, min_count=4, language="es") == []

    # Pero un bigrama/trigrama repetido SÍ se detecta en español
    monotonous_es = (
        "En el año 1912 se registró el primer aviso. "
        "En el año 1914 se amplió el muelle norte. "
        "En el año 1916 llegaron nuevos inspectores. "
        "En el año 1918 se archivó el expediente oficial. "
        "Nadie volvió a abrir aquella carpeta."
    )
    assert detect_same_starter_monotony(monotonous_es, max_ratio=0.45, min_count=4, language="es")


def test_english_token_leakage_detected_in_spanish_narration_and_story_bible() -> None:
    """Detecta tokens en inglés (`BC`, `AD`, `BCE`, `Evidence`, `Scene`) en narración y Story Bible ES."""
    leaked_text = "En 1250 BC se registró la Scene 2 con nueva Evidence del colapso."
    leaks = detect_english_token_leakage_in_spanish(leaked_text)
    assert any(tok.upper() == "BC" for tok in leaks)
    assert any(tok.lower() == "scene" for tok in leaks)
    assert any(tok.lower() == "evidence" for tok in leaks)

    clean_text = "En 1250 a. C., durante el siglo XIII a. C., se hallaron tablillas en 1912 con evidencia escrita."
    assert detect_english_token_leakage_in_spanish(clean_text) == []

    leaked_sb = StoryBible(
        canonical_subject="Colapso de la Edad de Bronce",
        canonical_location="Mediterráneo Oriental",
        canonical_timeframe="1250 BC–1150 BCE",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 BC", event="Tensiones en el comercio marítimo"),
            StoryBibleTimelineEntry(date="1180 BC", event="Caída de Ugarit"),
        ],
        canonical_entities=["Ugarit", "Micenas"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Scene 1: El aviso",
                narrative_focus="Evidence de crisis comercial",
                time_window="1250 BC–1200 BC",
                events_covered=["Comercio en crisis"],
                do_not_cover_yet=["Caída de Ugarit"],
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="La caída de Ugarit",
                narrative_focus="Cartas finales en 1180 a. C.",
                time_window="1190 a. C.–1180 a. C.",
                events_covered=["Caída de Ugarit"],
                do_not_cover_yet=[],
            ),
        ],
    )
    sb_leaks = detect_story_bible_english_leakage(leaked_sb, language="es")
    assert sb_leaks
    assert any("BC" in item or "BCE" in item for item in sb_leaks)
    assert any("Scene" in item for item in sb_leaks)
    assert any("Evidence" in item for item in sb_leaks)

    outline_issues = validate_story_bible_outline(leaked_sb, language="es")
    assert any(iss.kind == "english_token_leakage" for iss in outline_issues)

    # También bloquea en run_script_console_qa_gate
    misterio_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")
    doc = ScriptDocument(
        job_id="es_en_leak_test",
        channel_id=misterio_cfg.channel_id,
        title="El colapso de 1250 BC",
        language="es",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Scene 1",
                narration_text="Hacia 1250 BC, la Evidence encontrada mostró un cambio brusco.",
                visual_prompt="Tablillas antiguas",
                mood="mysterious",
                date_label="1250 BC",
            )
        ],
    )
    report = run_script_console_qa_gate(doc, channel_cfg=misterio_cfg)
    assert [e for e in report.errors if e.category == "english_token_leakage"]


def test_spanish_signed_year_formatting_and_story_bible_normalization() -> None:
    """`format_signed_year`, `format_signed_year_range` y `normalize_story_bible_outline` usan formato `a. C.` en `es`."""
    assert format_signed_year(-1250, language="es") == "1250 a. C."
    assert format_signed_year(1912, language="es") == "1912"
    assert format_signed_year_range(-1250, -1190, language="es") == "1250 a. C.–1190 a. C."
    assert format_signed_year(-1250, language="en") == "1250 BC"

    sb = StoryBible(
        canonical_subject="Colapso del Bronce",
        canonical_location="Egeo",
        canonical_timeframe="1250 a. C.–1180 a. C.",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 a. C.", event="Crisis inicial"),
            StoryBibleTimelineEntry(date="1180 a. C.", event="Caída de palacios"),
        ],
        canonical_entities=["Micenas", "Ugarit"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="El primer aviso",
                narrative_focus="Presión comercial",
                time_window="1250 a. C.–1180 a. C.",
                events_covered=["Crisis inicial"],
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Legado posterior",
                narrative_focus="Secuelas del colapso",
                time_window="1200 a. C.",
                events_covered=["Secuelas"],
            ),
        ],
    )
    norm_sb, changed = normalize_story_bible_outline(sb, language="es")
    assert changed is True
    assert norm_sb.scene_outline[-1].time_window == "1180 a. C.+"
    assert "BC" not in (norm_sb.scene_outline[-1].time_window or "")

    py, dl = stage_script.derive_scene_date_from_own_context(
        "Las ciudades reconstruyeron sus rutas siglos después.",
        outline_item=None,
        is_epilogue=True,
        language="es",
    )
    assert py == "Secuelas y legado"
    assert dl == "Secuelas y legado"


def test_spanish_tts_pitch_config_and_historical_normalization_for_edge_and_kokoro(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida `pitch`/`rate` en `relatos_nocturnos_es.yaml` y normalización histórica ES (`a. C.`, `d. C.`, `siglo XIII`)."""
    import sys
    import types

    from src.providers.tts import EdgeTTSProvider
    from src.tts_text_normalizer import normalize_spanish_historical_for_tts, normalize_text_for_tts

    relatos, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")
    misterio, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")
    assert relatos.tts.provider == "edge"
    assert 0.85 <= relatos.tts.speed <= 0.90  # -10% a -15%
    assert relatos.tts.pitch == "-4Hz"
    assert EdgeTTSProvider._format_rate(relatos.tts.speed) == "-12%"
    assert misterio.tts.provider == "edge"
    assert misterio.tts.speed >= 0.95

    # Normalización histórica en español (solo para TTS)
    raw = "En el siglo XIII a. C., hacia 1250 a. C., y luego en 79 d. C. entre los siglos XII y XIII."
    spoken = normalize_spanish_historical_for_tts(raw)
    assert "siglo trece antes de Cristo" in spoken
    assert "1250 antes de Cristo" in spoken
    assert "79 después de Cristo" in spoken
    assert "siglos doce y trece" in spoken
    assert "a. C." not in spoken
    assert "d. C." not in spoken

    tts_full = normalize_text_for_tts("Ocurrió en 1250 a. C. en el siglo XIII.", language="es")
    assert "1250 antes de Cristo" in tts_full
    assert "siglo trece" in tts_full

    # EdgeTTSProvider pasa `rate`, `pitch` y texto histórico normalizado a edge_tts.Communicate
    captured: list[dict[str, object]] = []

    class _FakeCommunicate:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

        async def save(self, path: str) -> None:
            Path(path).write_bytes(b"fake-mp3")

    fake_edge_mod = types.SimpleNamespace(Communicate=_FakeCommunicate)
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_mod)
    monkeypatch.setattr(
        "src.providers.tts._convert_to_standard_wav",
        lambda src, dst, logger=None, **_kwargs: (Path(dst).write_bytes(b"RIFF"), 2.5)[1],
    )

    edge_provider = EdgeTTSProvider(language="es", pitch=relatos.tts.pitch, fallback_to_kokoro=False)
    out_wav = tmp_path / "es_edge.wav"
    dur = edge_provider.synthesize(
        "En 1250 a. C., durante el siglo XIII a. C., cayó la ciudad.",
        relatos.tts.voice,
        out_wav,
        speed=relatos.tts.speed,
    )
    assert dur == pytest.approx(2.5)
    assert len(captured) == 1
    assert captured[0]["voice"] == relatos.tts.voice
    assert captured[0]["rate"] == "-12%"
    assert captured[0]["pitch"] == "-4Hz"
    assert "1250 antes de Cristo" in str(captured[0]["text"])
    assert "siglo trece antes de Cristo" in str(captured[0]["text"])


def test_whisper_requires_explicit_spanish_language_and_subtitles_support_utf8(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Whisper recibe `language='es'` explícito (sin autodetección) y ASS/SRT preservan UTF-8 completo."""
    import sys
    import types
    import numpy as np

    from src.subtitles import align_audio_with_whisper, compile_ass_subtitles, DOCUMENTARY_SUBTITLE_STYLE

    dummy_wav = tmp_path / "voice.wav"
    dummy_wav.write_bytes(b"RIFF")

    captured_lang: list[object] = []

    class _FakeWord:
        def __init__(self, word: str, start: float, end: float) -> None:
            self.word = word
            self.start = start
            self.end = end
            self.probability = 0.99

    class _FakeSeg:
        def __init__(self) -> None:
            self.words = [_FakeWord("¿Qué", 0.0, 0.4), _FakeWord("ocurrió", 0.4, 0.9), _FakeWord("en", 0.9, 1.1), _FakeWord("Ñuñoa?", 1.1, 1.6)]

    class _FakeWhisperModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, audio: object, **kwargs: object) -> tuple[list[object], object]:
            captured_lang.append(kwargs.get("language"))
            return [_FakeSeg()], None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_FakeWhisperModel))
    monkeypatch.setattr("src.subtitles._load_audio_16k_mono", lambda p, logger=None: np.zeros(1600, dtype=np.float32))
    monkeypatch.setattr("src.subtitles._detect_whisper_device", lambda: ("cpu", "int8"))

    with pytest.raises(ValueError):
        align_audio_with_whisper(dummy_wav, "", test_mode=True)

    ts = align_audio_with_whisper(dummy_wav, "es-419", test_mode=True)
    assert captured_lang == ["es"]
    assert ts.language == "es-419"

    ass_path = compile_ass_subtitles(ts, DOCUMENTARY_SUBTITLE_STYLE, tmp_path / "es.ass")
    ass_raw = ass_path.read_text(encoding="utf-8")
    assert "Liberation Sans" in ass_raw
    assert "¿Qué" in ass_raw and "ocurrió" in ass_raw and "Ñuñoa?" in ass_raw


def test_video_ui_i18n_complete_spanish_mapping_and_uppercase_accent_typography() -> None:
    """Valida el mapeo completo de etiquetas ES de video/tarjetas y line-height seguro para tildes/`Ñ` en mayúsculas."""
    import re
    from src.i18n import t
    from src.visual_scenes import EvidenceCardData, render_evidence_card_html

    expected_es_labels = {
        "labels.evidence_file_prefix": "EXPEDIENTE #",
        "labels.date": "FECHA",
        "labels.location": "UBICACIÓN",
        "labels.subjects": "SUJETOS",
        "labels.subject": "SUJETO",
        "labels.status": "ESTADO",
        "labels.open_dossier": "EXPEDIENTE ABIERTO",
        "labels.unresolved": "SIN RESOLVER",
        "labels.key_evidence": "EVIDENCIA CLAVE",
        "labels.archive_log": "REGISTRO DE ARCHIVO",
        "labels.period": "PERÍODO",
        "labels.record": "REGISTRO",
        "labels.network_topology": "TOPOLOGÍA DE RED",
        "labels.seismic_trace": "TRAZA SÍSMICA",
        "labels.signal_trace": "TRAZA DE SEÑAL",
    }
    for key, expected in expected_es_labels.items():
        assert t(key, "es") == expected

    card = EvidenceCardData(
        file_number=1,
        subject_header="COLAPSO DEL BRONCE",
        title="Tablillas de Ugarit",
        date="1250 a. C.",
        location="Ugarit, Mediterráneo Oriental",
        subjects="Comerciantes y escribas",
        status=t("labels.unresolved", "es"),
        key_evidence=("Las tablillas registraron ataques marítimos en la costa norte.",),
        excerpt_label=t("labels.archive_excerpt", "es"),
        excerpt_text="",
    )
    html_out = render_evidence_card_html(card, language="es")
    for es_lbl in ("EXPEDIENTE #01", "FECHA", "UBICACIÓN", "SUJETOS", "ESTADO", "SIN RESOLVER", "EVIDENCIA CLAVE"):
        assert es_lbl in html_out
    for en_lbl in ("EVIDENCE FILE", "OPEN DOSSIER", "UNRESOLVED", "KEY EVIDENCE", "ARCHIVE LOG"):
        assert en_lbl not in html_out

    # Interlineado mínimo para que ÁÉÍÓÚÑ no toquen la línea de arriba (confesiones: 1.04, verificado en render)
    for rel, min_line_height in (
        ("templates/cards/evidence_card.html", 1.08),
        ("templates/thumbnails/archive_documentary.html", 1.08),
        ("templates/thumbnails/mystery_editorial.html", 1.08),
        ("templates/thumbnails/relatos_nocturnos.html", 1.08),
        ("templates/thumbnails/confesiones_venganza.html", 1.04),
    ):
        css = (REPO_ROOT / rel).read_text(encoding="utf-8")
        heights = [float(m.group(1)) for m in re.finditer(r"line-height:\s*([0-9.]+)", css)]
        assert heights and min(heights) >= min_line_height, f"{rel} tiene line-height < {min_line_height} ({heights})"
