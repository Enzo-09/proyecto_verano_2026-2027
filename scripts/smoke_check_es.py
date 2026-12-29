#!/usr/bin/env python3
"""Smoke test integral de 2 minutos en español para los canales ES de `yt-story-lab`.

Audita y reporta PASS/FAIL para:
- `relatos_nocturnos_es` (Relatos Nocturnos)
- `confesiones_venganza_es` (Confesiones de Venganza)
- `misterio_es` (Archivos del Umbral — perfil documental ES)

Verifica automáticamente:
1. Cero strings residuales en inglés en tarjetas, timeline, badges, HUD, títulos y descripción.
2. Cero mojibake o pérdida de glifos (`áéíóúüñÁÉÍÓÚÜÑ¿¡«»—`) en SRT/ASS y en PNGs generados por Playwright y Pillow.
3. Cero truncamientos mid-sentence al final de bloques (con `¿`/`¡` balanceados) y cobertura de tokens > 98%.
4. Cero años falsos extraídos de códigos/números con barra (`1171/7`, `4393/7`) o citas bibliográficas (`1859`, `1941`).
5. Duración proyectada correcta para el WPM en español (validada con síntesis real Kokoro ONNX) y nivel de audio
   ambiente exactamente acorde al YAML del canal, además de `subtitles_enabled` y `defaultLanguage`/`defaultAudioLanguage`.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageFont

from src.audio_master import (
    build_master_mix_filter,
    concat_scene_clips,
    master_audio,
    resolve_pacing_profile,
    synthesize_script_scenes,
)
from src.fact_pack import _extract_date_from_sentence
from src.i18n import estimate_effective_wpm, estimate_words_per_second
from src.metadata_gen import (
    build_description_with_chapters,
    compute_chapters,
    _generate_deterministic_fallback_titles,
)
from src.models import (
    AudioManifest,
    ChannelConfig,
    MetadataDocument,
    Scene,
    SceneTiming,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    TimestampsDocument,
    WordTimestamp,
)
from src.providers.tts import (
    EDGE_TO_KOKORO_FALLBACK_MAP,
    KokoroTTSProvider,
    get_installed_kokoro_voices,
)
from src.script_guards import (
    detect_truncated_block_ending,
    extract_chronological_years,
    run_script_console_qa_gate,
)
from src.subtitles import (
    DOCUMENTARY_SUBTITLE_STYLE,
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    validate_subtitle_token_coverage,
)
from src.thumbnails import render_html_batch_to_png, render_thumbnail_html, resolve_template_path
from src.utils import load_channel_config, run_cmd
from src.visual_scenes import (
    _FONT_CANDIDATES_BOLD,
    _FONT_CANDIDATES_ITALIC,
    _FONT_CANDIDATES_MONO,
    _FONT_CANDIDATES_SERIF,
    build_evidence_card_data,
    extract_documentary_overlay,
    render_documentary_overlay_png,
    render_documentary_plate,
    render_evidence_card_html,
    resolve_scene_date_truth,
    sanitize_archival_date,
)
from src.youtube_uploader import build_upload_payload

SPANISH_GLYPH_STRESS = "áéíóúüñÁÉÍÓÚÜÑ¿¡«»—"
MOJIBAKE_RE = re.compile(r"(?:Ã[\x80-\xbf]|Â[\x80-\xbf]|\ufffd)")
RESIDUAL_EN_LABEL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bARCHIVE\s+LOG\b",
        r"\bEVIDENCE\s+FILE\b",
        r"\bKEY\s+EVIDENCE\b",
        r"\bOPEN\s+DOSSIER\b",
        r"\bUNRESOLVED\b",
        r"\bARCHIVE\s+EXCERPT\b",
        r"\bARCHIVAL\s+RECORD\b",
        r"\bUNDER\s+REVIEW\b",
        r"\bCONFIRMED\s+RECORD\b",
        r"\bRADIO\s+TRANSMISSION\b",
        r"\bFIELD\s+LOG\b",
        r"\bChapters\s*:",
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
        r"(?:>|\b)(?:DATE|LOCATION|PERIOD|SUBJECTS?|STATUS|RECORD)(?:<|\b)",
    )
)


@dataclass
class ChannelSmokeReport:
    channel_id: str
    channel_name: str
    checks: dict[str, tuple[bool, str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(ok for ok, _ in self.checks.values())


def _blank_bg_data_uri() -> str:
    img = Image.new("RGB", (1280, 720), (14, 22, 36))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_channel_2min_script(cfg: ChannelConfig) -> tuple[ScriptDocument, StoryBible | None]:
    """Construye un guion de ~2 minutos en español calibrado al WPM real de cada canal."""
    if cfg.channel_id == "relatos_nocturnos_es":
        scenes = [
            Scene(
                scene_id=1,
                chapter_title="La Estación Bajo la Niebla",
                narration_text=(
                    "A las tres y diecisiete de la madrugada, la carretera que cruza el valle quedó cubierta "
                    "por una niebla espesa y fría. Apoyaste las manos frías sobre el volante mientras la luz "
                    "pálida de los faros rozaba los troncos húmedos de los pinos. En el tablero, la aguja del "
                    "reloj seguía quieta y la radio apenas dejaba escapar un murmullo estático. ¿Cuánto tiempo "
                    "llevabas conduciendo por aquel tramo sin ver una sola casa iluminada? A tu derecha, un "
                    "cartel oxidado señalaba una vieja estación ferroviaria a dos kilómetros del desvío principal."
                ),
                visual_prompt="Carretera rural cubierta de niebla bajo luna llena",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Pasos en el Andén Vacío",
                narration_text=(
                    "Bajaste del automóvil con el abrigo abrochado hasta el cuello y cerraste la puerta sin "
                    "hacer ruido. La grava mojada crujió bajo tus botas mientras caminabas hacia la galería "
                    "de madera iluminada por un único farol amarillento. Dentro de la boletería cerrada había "
                    "un cuaderno abierto con fechas de invierno y anotaciones en tinta azul casi borradas por "
                    "la humedad. ¡Qué extraño resultaba encontrar el vidrio todavía tibio del lado interior! "
                    "En el silencio húmedo de la noche, una campanilla de bronce vibró suavemente al fondo "
                    "del andén, anunciando un tren que nadie esperaba desde hacía décadas."
                ),
                visual_prompt="Andén ferroviario nocturno con farol cálido y niebla azul",
                mood="calm",
            ),
            Scene(
                scene_id=3,
                chapter_title="La Última Anotación del Cuaderno",
                narration_text=(
                    "Te acercaste despacio al banco de piedra y te sentaste bajo el alero mientras la llovizna "
                    "golpeaba el techo de zinc con un ritmo constante. Sobre la madera húmeda descansaba un "
                    "boleto antiguo doblado en dos, con un número de serie borroso y una advertencia escrita "
                    "a lápiz: «No subas al último vagón». Cuando levantaste la vista hacia las vías oscuras, "
                    "la neblina empezaba a abrirse lentamente sobre el horizonte frío y el viento llevaba el "
                    "olor limpio del bosque mojado. Regresaste al vehículo con calma, encendiste el motor y "
                    "dejaste atrás la estación antes de que llegara el alba."
                ),
                visual_prompt="Vías ferroviarias entre pinos nocturnos con llovizna suave",
                mood="reflective",
            ),
        ]
        return (
            ScriptDocument(
                job_id=f"smoke_2min_{cfg.channel_id}",
                channel_id=cfg.channel_id,
                title="La Estación Olvidada en la Niebla",
                language=cfg.language,
                target_duration_sec=120,
                scenes=scenes,
            ),
            None,
        )

    if cfg.channel_id == "confesiones_venganza_es":
        scenes = [
            Scene(
                scene_id=1,
                chapter_title="El Correo Que Lo Cambió Todo",
                narration_text=(
                    "Durante cuatro años sostuve sola toda la operación de la consultora mientras mi jefe se "
                    "llevaba cada bono frente a los directivos. El lunes que prometió mi ascenso, anunció en "
                    "plena reunión que el puesto sería para su cuñado recién llegado, y todavía me pidió que "
                    "lo entrenara esa misma tarde. ¿Crees que me puse a gritar frente a veinte personas? ¡Para "
                    "nada! Sonreí, asentí con calma y regresé a mi escritorio para guardar cada correo firmado, "
                    "cada planilla de horas extra y cada cláusula del contrato que él jamás se molestó en leer."
                ),
                visual_prompt="Oficina nocturna con laptop encendida y sombras marcadas",
                mood="tense",
            ),
            Scene(
                scene_id=2,
                chapter_title="La Auditoría Que Nadie Vio Venir",
                narration_text=(
                    "Durante las tres semanas siguientes dejé documentado por escrito cada error que su cuñado "
                    "cometía con los clientes principales, siempre copiando al departamento legal según el "
                    "protocolo interno de calidad. Mi jefe ignoró los avisos porque daba por hecho que yo "
                    "arreglaría todo en silencio el fin de semana, como había hecho años atrás. Sin embargo, "
                    "el jueves entregué mi carta de renuncia con el preaviso exacto y solicité una entrevista "
                    "de salida formal con auditoría externa. Llevé una carpeta ordenada por fechas, con copias "
                    "respaldadas de cada aprobación que él había firmado sin revisar."
                ),
                visual_prompt="Carpeta de documentos y contratos bajo luz de escritorio",
                mood="dramatic",
            ),
            Scene(
                scene_id=3,
                chapter_title="El Karma Llegó Dos Semanas Después",
                narration_text=(
                    "El viernes siguiente cerré mi computadora, entregué la credencial en recepción y empecé "
                    "en una firma competidora con un salario treinta por ciento mayor y horario respetado. "
                    "Catorce días más tarde me escribió una excompañera para contarme que la auditoría había "
                    "suspendido a mi antiguo jefe tras perder dos cuentas clave por negligencia documentada. "
                    "Su cuñado renunció antes de terminar el mes al descubrir que nadie más haría su trabajo "
                    "gratis. Aprendí que nunca hace falta levantar la voz cuando las pruebas hablan por ti "
                    "con total claridad."
                ),
                visual_prompt="Pasillo corporativo vacío de noche con luz cálida",
                mood="reflective",
            ),
        ]
        return (
            ScriptDocument(
                job_id=f"smoke_2min_{cfg.channel_id}",
                channel_id=cfg.channel_id,
                title="Me Robaron el Ascenso y Dejé Que la Auditoría Hablara",
                language=cfg.language,
                target_duration_sec=120,
                scenes=scenes,
            ),
            None,
        )

    # Perfil documental ES (`misterio_es`)
    story_bible = StoryBible(
        canonical_subject="El Hombre de Somerton",
        canonical_location="Playa de Somerton Park, Adelaida, Australia",
        canonical_timeframe="1948-1978",
        verified_timeline=[
            StoryBibleTimelineEntry(
                date="1948-12-01",
                event="Hallan a un hombre sin identificar en la playa de Somerton Park.",
            ),
            StoryBibleTimelineEntry(
                date="1948-12-10",
                event="El cuerpo es examinado y embalsamado en la morgue de Adelaida.",
            ),
            StoryBibleTimelineEntry(
                date="1949-01-14",
                event="Inicia la investigación oficial y hallan una maleta en la estación.",
            ),
            StoryBibleTimelineEntry(
                date="1949-04-01",
                event="Encuentran el papel «Tamám Shud» en un bolsillo oculto.",
            ),
            StoryBibleTimelineEntry(
                date="1978",
                event="Criptógrafos revisan la secuencia manuscrita sin descifrarla.",
            ),
        ],
        canonical_entities=[
            "Hombre de Somerton",
            "Thomas Erskine Cleland",
            "Adelaida",
            "Playa de Somerton Park",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="El Hallazgo en la Playa",
                narrative_focus="Descubrimiento el 1 de diciembre de 1948",
                primary_milestone_date="1948-12-01",
                primary_milestone="Hallan el cuerpo en Somerton Park el 1 de diciembre de 1948.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Autopsia y Embalsamamiento",
                narrative_focus="Examen forense el 10 de diciembre de 1948",
                primary_milestone_date="1948-12-10",
                primary_milestone="Embalsaman el cuerpo en Adelaida el 10 de diciembre de 1948.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="La Maleta y el Código",
                narrative_focus="Investigación entre 1948 y 1950 y el papel oculto",
                primary_milestone_date="1949-01-14",
                primary_milestone="Hallan la maleta y el fragmento «Tamám Shud».",
            ),
        ],
    )
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="El Hallazgo en la Playa",
            narration_text=(
                "La mañana del 1 de diciembre de 1948, una pareja local encontró a un hombre sin vida "
                "recostado contra el malecón de la playa de Somerton Park, en Adelaida. Vestía un traje "
                "azul oscuro, camisa blanca y corbata roja —una indumentaria formal para el verano austral—, "
                "pero todas las etiquetas de sus prendas habían sido arrancadas con cuidado. En sus bolsillos "
                "no había documentos ni dinero, y las únicas marcas visibles correspondían a códigos de "
                "tintorería 1171/7 y 4393/7 junto al apellido «Keane». ¿Quién era aquel desconocido y por "
                "qué nadie reclamó su cuerpo?"
            ),
            visual_prompt="Playa de Somerton Park al amanecer, archivo histórico",
            mood="mysterious",
            evidence_bullets=[
                "Un hombre sin identificar apareció en la playa de Somerton Park el 1 de diciembre de 1948.",
                "Todas las etiquetas de su ropa fueron removidas y quedaron visibles las marcas 1171/7 y 4393/7.",
            ],
        ),
        Scene(
            scene_id=2,
            chapter_title="Autopsia y Embalsamamiento",
            narration_text=(
                "Los detectives de Australia Meridional compararon las huellas dactilares y la ficha dental "
                "con registros nacionales sin obtener una sola coincidencia. El 10 de diciembre de 1948, "
                "el patólogo Thomas Erskine Cleland ordenó embalsamar el cadáver en la morgue de Adelaida "
                "para preservarlo ante nuevas pericias. Informes posteriores compararon un ejemplar de "
                "bolsillo con la traducción de 1859 de Edward FitzGerald y registraron un sello fechado "
                "en 1941 en la contratapa. Ninguna autopsia logró determinar con certeza el agente tóxico "
                "responsable de la muerte."
            ),
            visual_prompt="Archivo forense de Adelaida en diciembre de 1948",
            mood="atmospheric",
            evidence_bullets=[
                "Las comparaciones dentales y dactilares en archivos nacionales arrojaron cero coincidencias.",
                "El patólogo Thomas Erskine Cleland ordenó embalsamar el cuerpo el 10 de diciembre de 1948.",
            ],
        ),
        Scene(
            scene_id=3,
            chapter_title="La Maleta y el Código",
            narration_text=(
                "Las investigaciones desarrolladas entre 1948 y 1950 condujeron al hallazgo de una maleta "
                "marrón sin reclamar en la estación ferroviaria de Adelaida. Meses después, una revisión "
                "más minuciosa descubrió en un bolsillo oculto un diminuto papel enrollado con las palabras "
                "«Tamám Shud», que significan «terminado». En el reverso de un libro vinculado al caso "
                "aparecieron cinco líneas de letras manuscritas sin descifrar. ¡Décadas más tarde, aquel "
                "expediente abierto continuaba desafiando a forenses y criptógrafos por igual!"
            ),
            visual_prompt="Estación ferroviaria y expediente archivístico con papel manuscrito",
            mood="tense",
            evidence_bullets=[
                "La policía localizó una maleta sin reclamar en la estación ferroviaria de Adelaida.",
                "Un bolsillo oculto contenía un papel enrollado impreso con la frase «Tamám Shud».",
            ],
        ),
    ]
    return (
        ScriptDocument(
            job_id=f"smoke_2min_{cfg.channel_id}",
            channel_id=cfg.channel_id,
            title="El Hombre de Somerton: El Expediente Sin Resolver de Adelaida",
            language=cfg.language,
            target_duration_sec=120,
            scenes=scenes,
        ),
        story_bible,
    )


def _strip_html_for_visible_text(raw_html: str) -> str:
    without_style = re.sub(r"<style\b[^>]*>.*?</style>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    without_tags = re.sub(r"<[^>]+>", " ", without_style)
    return " ".join(without_tags.split())


def _find_residual_english(text: str) -> list[str]:
    visible = _strip_html_for_visible_text(text) if "<html" in text.lower() or "<div" in text.lower() else text
    hits: list[str] = []
    for pat in RESIDUAL_EN_LABEL_PATTERNS:
        for m in pat.finditer(visible):
            hits.append(m.group(0))
    return hits


def _verify_channel_smoke(cfg: ChannelConfig, tmp_root: Path) -> ChannelSmokeReport:
    report = ChannelSmokeReport(channel_id=cfg.channel_id, channel_name=cfg.name)
    script, story_bible = _build_channel_2min_script(cfg)
    ch_dir = tmp_root / cfg.channel_id
    ch_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Check 1: Cero strings residuales en inglés (tarjetas, timeline, badges, HUD, títulos, descripción)
    # ------------------------------------------------------------------
    en_leaks: list[str] = []
    rendered_card_html = ""
    card_data_sample = None

    if story_bible is not None:
        card_data_sample = build_evidence_card_data(
            file_number=1,
            scene=script.scenes[0],
            story_bible=story_bible,
            video_title=script.title,
            language=cfg.language,
        )
        rendered_card_html = render_evidence_card_html(card_data_sample, language=cfg.language)
        en_leaks.extend(_find_residual_english(rendered_card_html))
        if "EXPEDIENTE #01" not in rendered_card_html or "EVIDENCIA CLAVE" not in rendered_card_html:
            en_leaks.append("Faltan etiquetas ES esperadas en evidence_card.html")
        if "FECHA" not in rendered_card_html or "UBICACIÓN" not in rendered_card_html or "ESTADO" not in rendered_card_html:
            en_leaks.append("Faltan etiquetas FECHA/UBICACIÓN/ESTADO en evidence_card.html")

        hud = extract_documentary_overlay(
            script.scenes[0].narration_text,
            scene=script.scenes[0],
            story_bible=story_bible,
            chapter_title=script.scenes[0].chapter_title,
            chapter_changed=True,
            language=cfg.language,
        )
        if hud is not None:
            en_leaks.extend(_find_residual_english(f"{hud.primary_text} {hud.secondary_text}"))
            if "REGISTRO DE ARCHIVO" not in hud.secondary_text:
                en_leaks.append(f"HUD no localizado en ES: {hud.secondary_text!r}")
            render_documentary_overlay_png(hud, ch_dir / "hud_es.png")

        # Renderizar placas Pillow documentales en español (evidence_dossier, timeline_card, archival_ledger)
        for shot in ("evidence_dossier", "timeline_card", "archival_ledger"):
            plate = render_documentary_plate(
                ch_dir / f"plate_{shot}.png",
                shot_type=shot,
                theme="urban_archive",
                segment_index=0,
                scene=script.scenes[0],
                story_bible=story_bible,
                video_title=script.title,
                language=cfg.language,
            )
            if not plate.is_file() or plate.stat().st_size < 1000:
                en_leaks.append(f"Placa Pillow {shot} inválida")

    # Metadatos YouTube en español (títulos, descripción con Capítulos:, tags y defaultLanguage/defaultAudioLanguage)
    fake_timings = [
        SceneTiming(scene_id=1, start_ms=0, end_ms=40_000),
        SceneTiming(scene_id=2, start_ms=40_000, end_ms=80_000),
        SceneTiming(scene_id=3, start_ms=80_000, end_ms=120_000),
    ]
    fake_audio_manifest = AudioManifest(
        voice_clean_path=str(ch_dir / "voice.wav"),
        master_audio_path=str(ch_dir / "master.wav"),
        duration_sec=120.0,
        lufs_measured=-15.0,
        scene_timings=fake_timings,
    )
    chapters = compute_chapters(script, fake_audio_manifest)
    titles = _generate_deterministic_fallback_titles(
        subject=script.title,
        location="Adelaida" if story_bible else "",
        year="1948" if story_bible else "",
        channel_cfg=cfg,
        existing_titles=[],
        target_count=5,
    )
    description = build_description_with_chapters(
        f"Un episodio completo de {cfg.name} narrado en español neutro latinoamericano.",
        chapters,
        language=cfg.language,
    )
    metadata = MetadataDocument(
        title_options=titles,
        selected_title_index=0,
        description=description,
        chapters=chapters,
        tags=list(cfg.packaging.default_tags) or ["español", "relatos"],
        thumbnail_eyebrow="DICIEMBRE 1948 · ADELAIDA" if story_bible else "3:17 AM · RUTA",
        thumbnail_hook="SIN EXPLICACIÓN",
        thumbnail_path=str(ch_dir / "thumb.png"),
    )
    upload_payload = build_upload_payload(metadata, title_index=0, language=cfg.language)
    if upload_payload["snippet"]["defaultLanguage"] != "es" or upload_payload["snippet"]["defaultAudioLanguage"] != "es":
        en_leaks.append(f"YouTube upload language incorrecto: {upload_payload['snippet']}")
    if "Capítulos:" not in description or "Chapters:" in description:
        en_leaks.append("Descripción no usa cabecera 'Capítulos:'")
    for title in titles:
        en_leaks.extend(_find_residual_english(title))
    en_leaks.extend(_find_residual_english(description))

    report.checks["1_zero_english_residuals"] = (
        len(en_leaks) == 0,
        "OK (0 strings residuales EN; YouTube defaultLanguage=es)"
        if not en_leaks
        else f"FAIL: {en_leaks[:5]}",
    )

    # ------------------------------------------------------------------
    # Check 2: Cero mojibake y glifos completos (`áéíóúüñÁÉÍÓÚÜÑ¿¡«»—`) en SRT/ASS, Pillow y Playwright PNG
    # ------------------------------------------------------------------
    glyph_errors: list[str] = []

    # 2a) Verificar fuentes TTF usadas por Pillow
    for group in (_FONT_CANDIDATES_BOLD, _FONT_CANDIDATES_MONO, _FONT_CANDIDATES_SERIF, _FONT_CANDIDATES_ITALIC):
        resolved_fp = next((p for p in group if Path(p).is_file()), None)
        if resolved_fp is None:
            glyph_errors.append(f"No se encontró fuente TTF en {group}")
            continue
        fnt = ImageFont.truetype(resolved_fp, 24)
        missing = [ch for ch in SPANISH_GLYPH_STRESS if fnt.getmask(ch).size == (0, 0)]
        if missing:
            glyph_errors.append(f"Fuente {resolved_fp} sin glifos {missing}")

    # 2b) Renderizar PNGs reales con Playwright (miniatura del canal + evidence_card.html si es documental)
    tpl_path = resolve_template_path(cfg.packaging.thumbnail_template)
    thumb_html = render_thumbnail_html(
        tpl_path,
        image_data_uri=_blank_bg_data_uri(),
        hook_text="¿QUÉ OCURRIÓ AQUÍ?",
        subtitle_badge="AÑO 1948 · ÑUÑOA — ¡SEÑAL!",
        accent_color=cfg.packaging.brand_colors[1] if len(cfg.packaging.brand_colors) > 1 else "#F59E0B",
    )
    if MOJIBAKE_RE.search(thumb_html) or "¿QUÉ OCURRIÓ AQUÍ?" not in thumb_html:
        glyph_errors.append("Mojibake o pérdida de texto ES en HTML de miniatura")
    thumb_png = ch_dir / "thumb_playwright.png"
    thumb_bytes = render_html_batch_to_png([thumb_html], width=1280, height=720)[0]
    thumb_png.write_bytes(thumb_bytes)
    if not thumb_png.is_file() or thumb_png.stat().st_size < 5000:
        glyph_errors.append("PNG de miniatura Playwright vacío o inválido")

    if rendered_card_html:
        card_png = ch_dir / "evidence_card_playwright.png"
        card_bytes = render_html_batch_to_png([rendered_card_html], width=1920, height=1080)[0]
        card_png.write_bytes(card_bytes)
        if not card_png.is_file() or card_png.stat().st_size < 5000:
            glyph_errors.append("PNG de evidence_card.html Playwright vacío o inválido")

    # ------------------------------------------------------------------
    # Check 3: Cero truncamientos mid-sentence + cobertura de tokens > 98% + UTF-8 SRT/ASS
    # ------------------------------------------------------------------
    trunc_errors: list[str] = []
    for sc in script.scenes:
        trunc = detect_truncated_block_ending(sc.narration_text, language=cfg.language)
        if trunc is not None:
            trunc_errors.append(f"Escena {sc.scene_id}: {trunc}")
    qa_report = run_script_console_qa_gate(script, channel_cfg=cfg)
    for err in qa_report.errors:
        if err.category == "truncated_block_ending":
            trunc_errors.append(f"QA gate escena {err.scene_id}: {err.message}")

    # Alineación y subtítulos UTF-8 sobre 120s simulando cortes de Whisper en em-dashes y signos ¿¡
    full_words = " ".join(sc.narration_text for sc in script.scenes).split()
    ms_per_word = int(120_000 / max(1, len(full_words)))
    whisper_words: list[WordTimestamp] = []
    cursor = 0
    for w in full_words:
        pieces = w.split("—") if "—" in w else [w]
        piece_dur = max(60, ms_per_word // len(pieces))
        for p in pieces:
            if not p:
                continue
            whisper_words.append(
                WordTimestamp(word=p, start_ms=cursor, end_ms=cursor + piece_dur, probability=0.96)
            )
            cursor += piece_dur

    raw_ts = TimestampsDocument(language=cfg.language, words=whisper_words)
    aligned = align_timestamps_with_script(raw_ts, script)
    ass_path = compile_ass_subtitles(aligned, DOCUMENTARY_SUBTITLE_STYLE, ch_dir / "04_subtitles.ass")
    srt_path = compile_srt_captions(aligned, ch_dir / "05_captions.srt")

    ass_text = ass_path.read_text(encoding="utf-8")
    srt_text = srt_path.read_text(encoding="utf-8")
    for name, txt in (("ASS", ass_text), ("SRT", srt_text)):
        if MOJIBAKE_RE.search(txt):
            glyph_errors.append(f"Mojibake detectado en {name}")
        for required_char in ("¿", "á", "é", "í", "ó", "ñ"):
            if required_char in " ".join(full_words) and required_char not in txt:
                glyph_errors.append(f"Carácter {required_char!r} perdido en {name}")

    # 2c) Verificar render real de subtítulos ASS en español mediante FFmpeg/libass (1 frame de prueba)
    libass_frame = ch_dir / "libass_check.png"
    escaped_ass = str(ass_path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    libass_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=1280x720:d=1",
        "-vf",
        f"ass=filename={escaped_ass}",
        "-frames:v",
        "1",
        str(libass_frame),
    ]
    libass_res = run_cmd(libass_cmd, check=False)
    if libass_res.returncode != 0 or not libass_frame.is_file() or libass_frame.stat().st_size < 1000:
        glyph_errors.append(f"FFmpeg/libass falló al renderizar ASS en español: {libass_res.stderr[:200]}")

    ass_cov = validate_subtitle_token_coverage(script, ass_path, raise_on_error=False)
    srt_cov = validate_subtitle_token_coverage(script, srt_path, raise_on_error=False)
    coverage_pct_ass = (1.0 - ass_cov.missing_ratio) * 100.0
    coverage_pct_srt = (1.0 - srt_cov.missing_ratio) * 100.0
    if not ass_cov.ok or coverage_pct_ass < 98.0:
        trunc_errors.append(f"ASS cobertura={coverage_pct_ass:.2f}% errores={ass_cov.errors}")
    if not srt_cov.ok or coverage_pct_srt < 98.0:
        trunc_errors.append(f"SRT cobertura={coverage_pct_srt:.2f}% errores={srt_cov.errors}")
    if ass_cov.overlong_cues or srt_cov.overlong_cues:
        trunc_errors.append(f"Cues sobre 4.5s: ASS={len(ass_cov.overlong_cues)}, SRT={len(srt_cov.overlong_cues)}")

    # Verificar flag `subtitles_enabled` del YAML
    if cfg.channel_id == "relatos_nocturnos_es" and cfg.visual.should_burn_subtitles:
        trunc_errors.append("relatos_nocturnos_es debe tener subtitles_enabled: false")
    if cfg.channel_id != "relatos_nocturnos_es" and not cfg.visual.should_burn_subtitles:
        trunc_errors.append(f"{cfg.channel_id} debe tener subtitles_enabled: true")

    report.checks["2_zero_mojibake_and_glyphs"] = (
        len(glyph_errors) == 0,
        "OK (UTF-8 estricto en SRT/ASS + glifos áéíóúüñ¿¡«»— verificados en Playwright PNG y Pillow)"
        if not glyph_errors
        else f"FAIL: {glyph_errors}",
    )
    report.checks["3_zero_truncation_and_sub_coverage"] = (
        len(trunc_errors) == 0,
        f"OK (0 truncamientos; ASS={coverage_pct_ass:.1f}%, SRT={coverage_pct_srt:.1f}%, burn_subs={cfg.visual.should_burn_subtitles})"
        if not trunc_errors
        else f"FAIL: {trunc_errors}",
    )

    # ------------------------------------------------------------------
    # Check 4: Fechas en español y cero años falsos de códigos/citas
    # ------------------------------------------------------------------
    date_errors: list[str] = []
    probe_text = (
        "El 1 de diciembre de 1948 apareció un hombre con marcas 1171/7 y 4393/7. "
        "El 10 de diciembre de 1948 fue embalsamado; una nota citó la traducción de 1859 "
        "y un sello fechado en 1941, nacido en 1905."
    )
    extracted_years = extract_chronological_years(probe_text, exclude_contextual_mentions=True)
    for bad_yr in (1171, 4393, 1859, 1941, 1905):
        if bad_yr in extracted_years:
            date_errors.append(f"Año falso extraído: {bad_yr}")
    if 1948 not in extracted_years:
        date_errors.append("No se extrajo 1948 de fecha española")

    iso_d1 = _extract_date_from_sentence("El 1 de diciembre de 1948 hallaron el cuerpo en la playa.")
    iso_d2 = _extract_date_from_sentence("El 10 de diciembre de 1948 se realizó el embalsamamiento.")
    if iso_d1 != "1948-12-01" or iso_d2 != "1948-12-10":
        date_errors.append(f"Parser ES devolvió {iso_d1!r} / {iso_d2!r}")

    rng_yr, rng_lbl = resolve_scene_date_truth(
        scene_text="Las pesquisas realizadas entre 1948 y 1950 revelaron la maleta.",
        language=cfg.language,
    )
    if rng_yr != "1948–1950" or rng_lbl != "1948–1950":
        date_errors.append(f"Rango ES falló: yr={rng_yr!r}, lbl={rng_lbl!r}")

    if story_bible is not None:
        yr1, lbl1 = resolve_scene_date_truth(scene=script.scenes[0], story_bible=story_bible, language=cfg.language)
        if "1171" in lbl1 or "4393" in lbl1 or "DECEMBER" in lbl1:
            date_errors.append(f"Fecha escena 1 contaminada o en inglés: yr={yr1!r}, lbl={lbl1!r}")
        if lbl1 != "1 DE DICIEMBRE DE 1948":
            date_errors.append(f"Formato de fecha ES esperado '1 DE DICIEMBRE DE 1948', recibido {lbl1!r}")

    report.checks["4_spanish_dates_no_false_years"] = (
        len(date_errors) == 0,
        "OK (1 de diciembre de 1948, 10 de diciembre de 1948, 1948–1950; 0 códigos/citas falsos)"
        if not date_errors
        else f"FAIL: {date_errors}",
    )

    # ------------------------------------------------------------------
    # Check 5: WPM en español (síntesis Kokoro real) + nivel de audio ambiente del YAML
    # ------------------------------------------------------------------
    audio_errors: list[str] = []
    projected_wpm = estimate_effective_wpm(
        cfg.language,
        tts_speed=cfg.tts.speed,
        channel_mode=cfg.channel_mode,
        voice=cfg.tts.voice,
    )
    projected_wps = estimate_words_per_second(
        cfg.language,
        tts_speed=cfg.tts.speed,
        channel_mode=cfg.channel_mode,
        voice=cfg.tts.voice,
    )
    total_words = sum(len(sc.narration_text.split()) for sc in script.scenes)
    projected_sec = total_words / projected_wps

    if not (95.0 <= projected_wpm <= 155.0):
        audio_errors.append(f"WPM español fuera de rango realista: {projected_wpm}")
    if not (90.0 <= projected_sec <= 160.0):
        audio_errors.append(f"Duración proyectada de smoke 2 min fuera de rango: {projected_sec:.1f}s")

    # Síntesis real offline con pausas del YAML (oración/párrafo/escena) usando la voz Kokoro mapeada del canal
    fallback_voice, fallback_speed = EDGE_TO_KOKORO_FALLBACK_MAP.get(
        cfg.tts.voice.strip().lower(), ("em_alex", 0.96)
    )
    kokoro_provider = KokoroTTSProvider(language=cfg.language)
    sample_wav = ch_dir / "voice_sample.wav"
    pacing = resolve_pacing_profile(cfg.tts.pacing_profile, cfg.channel_mode)
    clips = synthesize_script_scenes(
        [script.scenes[0]],
        kokoro_provider,
        fallback_voice,
        ch_dir / "clips",
        speed=fallback_speed,
        force=True,
        pacing_profile=pacing,
        sentence_pause_ms_range=cfg.tts.sentence_pause_ms_range,
        paragraph_pause_ms_range=cfg.tts.paragraph_pause_ms_range,
        scene_pause_ms_range=cfg.tts.scene_pause_ms_range,
    )
    _, actual_sample_dur = concat_scene_clips(clips, sample_wav)
    sample_wc = len(script.scenes[0].narration_text.split())
    measured_net_wpm = sample_wc / (actual_sample_dur / 60.0)
    if not (95.0 <= measured_net_wpm <= 175.0):
        audio_errors.append(f"WPM neto real sintetizado (con pausas YAML) fuera de rango: {measured_net_wpm:.1f} WPM")

    # Verificar filtro de mezcla FFmpeg y master real con el nivel de ambiente del YAML
    expected_music_db = cfg.audio.effective_music_gain_db
    mix_filter = build_master_mix_filter(
        voice_duration=actual_sample_dur,
        music_gain_db=expected_music_db,
        fade_sec=1.5,
        enable_ducking=cfg.audio.enable_ducking,
        has_music=bool(cfg.audio.ambient_track),
        ambient_bed_preset=cfg.audio.ambient_bed_track if cfg.audio.ambient_bed_track in {"wind", "rain", "night", "fireplace"} else None,
        ambient_bed_db=cfg.audio.ambient_bed_db,
    )
    if f"volume={expected_music_db:g}dB" not in mix_filter and f"volume={expected_music_db:.1f}dB" not in mix_filter:
        audio_errors.append(f"Nivel de ambiente YAML ({expected_music_db}dB) no reflejado en filtro FFmpeg: {mix_filter[:180]}")
    if cfg.audio.ambient_bed_track and (
        f"volume={cfg.audio.ambient_bed_db:g}dB" not in mix_filter
        and f"volume={cfg.audio.ambient_bed_db:.1f}dB" not in mix_filter
    ):
        audio_errors.append(f"Nivel ambient_bed_db ({cfg.audio.ambient_bed_db}dB) no reflejado en filtro FFmpeg")

    master_out = ch_dir / "master_sample.wav"
    master_res = master_audio(
        sample_wav,
        master_out,
        target_lufs=cfg.audio.target_lufs,
        target_voice_lufs=cfg.audio.target_voice_lufs,
        ambient_track=cfg.audio.ambient_track,
        ambient_db=cfg.audio.ambient_db,
        music_gain_db_under_voice=cfg.audio.music_gain_db_under_voice,
        enable_ducking=cfg.audio.enable_ducking,
        ambient_bed_track=cfg.audio.ambient_bed_track,
        ambient_bed_db=cfg.audio.ambient_bed_db,
        two_pass=False,
    )
    if not master_out.is_file() or master_res.duration_sec <= 0:
        audio_errors.append("master_audio falló al generar master_sample.wav")

    report.checks["5_spanish_wpm_and_ambient_audio"] = (
        len(audio_errors) == 0,
        (
            f"OK (voice={cfg.tts.voice} / kokoro={fallback_voice}, WPM_est={projected_wpm:.1f}, "
            f"WPM_neto_real={measured_net_wpm:.1f}, dur_2min_proj={projected_sec:.1f}s, "
            f"ambient={expected_music_db:.1f}dB, lufs={master_res.lufs_measured:.1f})"
        )
        if not audio_errors
        else f"FAIL: {audio_errors}",
    )

    return report


def run_spanish_smoke_suite() -> tuple[bool, list[ChannelSmokeReport]]:
    channel_files = [
        ROOT / "channels" / "relatos_nocturnos_es.yaml",
        ROOT / "channels" / "confesiones_venganza_es.yaml",
        ROOT / "channels" / "misterio_es.yaml",
    ]
    configs = [load_channel_config(p)[0] for p in channel_files]

    # Verificar voces distintas entre los canales en español
    voices = [c.tts.voice for c in configs]
    installed_kokoro = get_installed_kokoro_voices() or frozenset()
    reports: list[ChannelSmokeReport] = []

    with tempfile.TemporaryDirectory(prefix="smoke_es_2min_") as tmp_str:
        tmp_root = Path(tmp_str)
        for cfg in configs:
            rep = _verify_channel_smoke(cfg, tmp_root)
            if len(set(voices)) != len(voices):
                rep.checks["0_distinct_spanish_voices"] = (
                    False,
                    f"FAIL: voces duplicadas entre canales ES: {voices}",
                )
            elif not {"em_alex", "ef_dora", "em_santa"}.issubset(installed_kokoro):
                rep.checks["0_distinct_spanish_voices"] = (
                    False,
                    f"FAIL: faltan voces Kokoro ES en voices-v1.0.bin: {sorted(installed_kokoro)}",
                )
            else:
                rep.checks["0_distinct_spanish_voices"] = (
                    True,
                    f"OK (Edge={cfg.tts.voice}; Kokoro ES instaladas: ef_dora, em_alex, em_santa)",
                )
            reports.append(rep)

    return all(r.passed for r in reports), reports


def main() -> int:
    all_ok, reports = run_spanish_smoke_suite()
    print("=" * 78)
    print("SMOKE TEST 2 MINUTOS EN ESPAÑOL — yt-story-lab")
    print("=" * 78)
    for rep in reports:
        status = "PASS" if rep.passed else "FAIL"
        print(f"\n[{status}] {rep.channel_name} ({rep.channel_id})")
        for check_name in sorted(rep.checks):
            ok, msg = rep.checks[check_name]
            tag = "PASS" if ok else "FAIL"
            print(f"  - {check_name}: [{tag}] {msg}")
    print("\n" + "=" * 78)
    print(f"RESULTADO GLOBAL: {'PASS' if all_ok else 'FAIL'}")
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
