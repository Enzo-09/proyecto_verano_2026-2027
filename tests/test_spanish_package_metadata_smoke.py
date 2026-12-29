"""Smoke test integral de `package_metadata` y render de miniatura Playwright en español (`language == 'es'`)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.metadata_gen import (
    PackageMetadataLLMOutput,
    _sanitize_package_output_after_retry,
    build_story_bible_eyebrow,
    compact_thumbnail_eyebrow,
    count_eyebrow_words,
    detect_residual_english_in_spanish_metadata,
    validate_package_metadata,
    validate_thumbnail_eyebrow,
    validate_thumbnail_hook,
)
from src.models import (
    BlueprintBlock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    ScriptBlueprint,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.thumbnails import (
    MAX_THUMBNAIL_BYTES,
    THUMBNAIL_HEIGHT,
    THUMBNAIL_WIDTH,
    render_thumbnail_from_params,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_spanish_bronze_age_fixtures() -> tuple[HistoricalCard, ScriptBlueprint, StoryBible]:
    card = HistoricalCard(
        exact_period="1250 a. C.",
        thumbnail_date_label="1250 A. C.",
        specific_location="Grecia y Chipre, Mediterráneo Oriental",
        verifiable_facts=[
            "Las tablillas de arcilla de Ugarit registraron ataques marítimos hacia 1200 a. C.",
            "Los palacios micénicos de Grecia fueron destruidos en pocas décadas.",
        ],
        period_material_vocabulary=["tablillas de arcilla", "bronce", "ánforas"],
        anachronisms_to_avoid=["acero moderno"],
        canonical_subject="Colapso de la Edad de Bronce",
        real_year="1250 a. C.",
        real_location="Grecia y Chipre",
        key_people=["Ammurapi"],
        verified_timeline=[
            FactSheetDate(date="1250 a. C.", event="Tensiones comerciales en el Mediterráneo Oriental"),
            FactSheetDate(date="1180 a. C.", event="Caída de los palacios micénicos y Ugarit"),
        ],
    )
    sb = StoryBible(
        canonical_subject="Colapso de la Edad de Bronce",
        canonical_location="Grecia, Mediterráneo Oriental",
        canonical_timeframe="1250 a. C.–1180 a. C.",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 a. C.", event="Tensiones en el comercio de bronce"),
            StoryBibleTimelineEntry(date="1180 a. C.", event="Caída de Ugarit y Micenas"),
        ],
        canonical_entities=["Grecia", "Chipre", "Ugarit", "Micenas", "Edad de Bronce"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="El aviso en las tablillas",
                narrative_focus="Crisis comercial en 1250 a. C.",
                time_window="1250 a. C.",
                events_covered=["Tensiones comerciales"],
            ),
        ],
    )
    bp = ScriptBlueprint(
        working_topic="El Colapso de la Edad de Bronce en Grecia y Chipre",
        era_and_setting="1250 a. C., Grecia y Chipre",
        environment="ancient_harbor",
        story_bible=sb,
        core_angle="Cómo cayeron en cadena los imperios del Mediterráneo en 1250 a. C.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            canonical_subject="Colapso de la Edad de Bronce",
            real_year="1250 a. C.",
            real_location="Grecia y Chipre",
            entities=[
                FactSheetEntity(name="Grecia", type="place", verified_role_or_detail="Palacios micénicos"),
                FactSheetEntity(name="Chipre", type="place", verified_role_or_detail="Centro de cobre del bronce"),
                FactSheetEntity(name="Ugarit", type="place", verified_role_or_detail="Puerto comercial clave"),
            ],
            key_dates=[FactSheetDate(date="1250 a. C.", event="Inicio de la crisis")],
            confirmed_facts=["Las rutas del estaño y el cobre se interrumpieron bruscamente."],
            disputed_or_unknown=["Origen exacto de los Pueblos del Mar."],
        ),
        visual_anchors=["Puerto antiguo en llamas al anochecer", "Tablillas de arcilla rotas"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="El aviso en las tablillas",
                target_words=220,
                purpose="hook_paradox",
                beats=["Hallazgo de cartas urgentes en Ugarit"],
            )
        ],
    )
    return card, bp, sb


def test_smoke_spanish_package_metadata_payload_and_thumbnail_render_with_accents_and_enie(
    tmp_path: Path,
) -> None:
    """Smoke test completo: valida payload `package_metadata` ES + rechaza inglés + renderiza PNG 1280x720 con tildes y `Ñ`."""
    misterio_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")
    card, bp, sb = _make_spanish_bronze_age_fixtures()

    # 1) Payload completo en español natural de YouTube pasa TODAS las validaciones deterministas sin errores
    valid_payload = PackageMetadataLLMOutput(
        title="El Colapso de la Edad de Bronce en Grecia",
        title_variants=[
            "Qué Destruyó a Grecia y Chipre en 1250 a. C.",
            "¿Por Qué Cayó la Edad de Bronce Sin Dejar Rastro?",
            "Las Últimas Cartas de Ugarit Antes del Silencio",
            "1250 a. C.: El Fin de Grecia y Chipre",
        ],
        thumbnail_eyebrow="1250 A. C. · GRECIA",
        thumbnail_hook="TODO COLAPSÓ",
        thumbnail_anchor_entities=["Grecia", "Chipre", "Edad de Bronce"],
        thumbnail_bg_prompt="Ancient Bronze Age Mediterranean harbor at dusk, moody dramatic lighting, subject on right",
        description=(
            "Hacia 1250 a. C., los grandes palacios de Grecia, Chipre y Ugarit dominaban el comercio del Mediterráneo.\n\n"
            "En apenas unas décadas, sus rutas comerciales se apagaron y sus archivos quedaron sepultados bajo cenizas."
        ),
        tags=[
            "edad de bronce",
            "colapso de la edad de bronce",
            "misterios históricos",
            "grecia antigua",
            "chipre",
            "ugarit",
            "historia antigua",
            "documental histórico",
            "archivos del umbral",
            "civilizaciones perdidas",
        ],
    )
    errors = validate_package_metadata(
        valid_payload,
        channel_cfg=misterio_cfg,
        blueprint=bp,
        historical_card=card,
        script_title=bp.working_topic,
    )
    assert errors == [], f"Payload ES válido no debería tener errores: {errors}"

    # Otros ejemplos válidos de hook y eyebrow en español (2–4 y 2–5 palabras, con tildes)
    for hook_es in ("TODO COLAPSÓ", "SIN EXPLICACIÓN", "EL ÚLTIMO REGISTRO"):
        assert validate_thumbnail_hook(
            hook_es,
            anchor_entities=["Grecia"],
            blueprint=bp,
            historical_card=card,
            title=valid_payload.title,
            script_title=bp.working_topic,
            language="es",
        ) == []

    assert validate_thumbnail_eyebrow("EDAD DE BRONCE · CHIPRE", misterio_cfg) == []
    assert validate_thumbnail_eyebrow("1250 A. C. · GRECIA", misterio_cfg, historical_card=card) == []

    # 2) Rechazo determinista de palabras en inglés residuales en título, eyebrow y hook cuando language == "es"
    assert detect_residual_english_in_spanish_metadata("1250 BC · GREECE")
    bad_en_payload = valid_payload.model_copy(
        update={
            "title": "The Bronze Age Collapse in Greece",
            "thumbnail_eyebrow": "1250 BC · GREECE",
            "thumbnail_hook": "EVERYTHING COLLAPSED",
        }
    )
    bad_errors = validate_package_metadata(
        bad_en_payload,
        channel_cfg=misterio_cfg,
        blueprint=bp,
        historical_card=card,
        script_title=bp.working_topic,
    )
    assert any("inglés" in e.lower() for e in bad_errors)
    assert any("thumbnail_eyebrow" in e for e in bad_errors)
    assert any("thumbnail_hook" in e for e in bad_errors)

    # 3) Compactador determinista en español: un eyebrow demasiado largo nunca aborta el job y queda en 2–5 palabras ES
    overlong_es = "Edad de Bronce Tardía · Siglo XIII a. C. en Grecia"
    compacted = compact_thumbnail_eyebrow(overlong_es, story_bible=sb, historical_card=card, language="es")
    assert 2 <= count_eyebrow_words(compacted) <= 5
    assert "BC" not in compacted

    sb_eyebrow = build_story_bible_eyebrow(sb, language="es")
    assert "A. C." in sb_eyebrow
    assert "BC" not in sb_eyebrow
    assert 2 <= count_eyebrow_words(sb_eyebrow) <= 5

    sanitized_after_retry = _sanitize_package_output_after_retry(
        valid_payload.model_copy(update={"thumbnail_eyebrow": overlong_es}),
        channel_cfg=misterio_cfg,
        blueprint=bp,
        historical_card=card,
        story_bible=sb,
        script_title=bp.working_topic,
    )
    assert 2 <= count_eyebrow_words(sanitized_after_retry.thumbnail_eyebrow) <= 5
    assert validate_thumbnail_eyebrow(sanitized_after_retry.thumbnail_eyebrow, misterio_cfg) == []

    # 4) Render real de miniatura 1280x720 en Playwright con tildes y `Ñ` en mayúsculas
    bg_path = tmp_path / "bg_es.png"
    Image.new("RGB", (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT), color=(18, 24, 38)).save(bg_path, format="PNG")
    out_thumb = tmp_path / "thumb_es_smoke.png"
    rendered_res = render_thumbnail_from_params(
        template_id="mystery_editorial.html",
        hook_text="EL ÚLTIMO AÑO",
        subtitle_badge="1250 A. C. · ESPAÑA",
        accent_color="#F59E0B",
        background_path=bg_path,
        output_path=out_thumb,
    )
    rendered = rendered_res.output_path
    assert rendered.is_file()
    assert 0 < rendered.stat().st_size < MAX_THUMBNAIL_BYTES
    with Image.open(rendered) as img:
        assert img.size == (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)
