"""Modelos Pydantic v2 de dominio y contratos de datos entre etapas del pipeline.

Cualquier modificación en este archivo debe actualizar CONTRACTS.md en el mismo cambio.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
import re
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

T = TypeVar("T", bound=BaseModel)

RESOLUTION_PATTERN = r"^\d{3,5}x\d{3,5}$"
HEX_COLOR_PATTERN = r"^#[0-9A-Fa-f]{6}$"
CHANNEL_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"

SourceType = Literal["reddit", "original"]
JobSourceMode = Literal["channel_default", "original", "reddit"]
ChannelMode = Literal[
    "sleep_history",
    "archive_documentary",
    "relatos_nocturnos",
    "confesiones_venganza",
]
VisualMode = Literal["scenes", "atmosphere"]
TTSProviderType = Literal["edge", "kokoro", "elevenlabs", "openai"]
VoiceRotationMode = Literal["fixed", "round_robin", "random"]
TTSPacingProfile = Literal["auto", "sleep_history", "archive_documentary", "audiobook", "uniform"]
VoicePostProcessProfile = Literal[
    "auto",
    "sleep_warm",
    "documentary_clear",
    "edge_broadcast",
    "audiobook_clean",
    "none",
]
MusicMode = Literal["default", "lofi", "none"]
IntroCardTheme = Literal["light", "dark"]
FactSheetEntityType = Literal["person", "ship", "place", "institution", "event"]
ToneProfile = Literal["calm_sleep", "investigative_documentary"]
NarrativeTense = Literal["past", "present"]
SleepPOVMode = Literal["second_person_pure", "third_person_intimate"]
TimeOfDayLock = Literal["dusk", "night", "pre-dawn"]
BlockPurpose = Literal[
    "hook_paradox",
    "setting_scene",
    "rising_detail",
    "turning_point",
    "aftermath",
    "reflection_outro",
]
QASeverity = Literal["none", "minor", "blocker"]
VisualQAStatus = Literal["PASS", "WARN", "FAIL"]
StageName = Literal["script", "tts", "subtitles", "video"]
StageCheckpointStatus = Literal["pending", "running", "completed", "failed", "skipped"]
QAIssueType = Literal[
    "continuity_reset",
    "prop_contradiction",
    "fact_hallucination",
    "tone_mismatch",
    "ai_cliche",
]


def _validate_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("El texto no puede estar vacío ni contener solo espacios.")
    return value


NonBlankStr = Annotated[str, AfterValidator(_validate_non_blank)]
LanguageCode = Annotated[str, Field(min_length=2, max_length=10), AfterValidator(_validate_non_blank)]
ResolutionStr = Annotated[str, Field(pattern=RESOLUTION_PATTERN)]
HexColorStr = Annotated[str, Field(pattern=HEX_COLOR_PATTERN)]


class StrictModel(BaseModel):
    """Modelo base estricto que rechaza campos no declarados."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# 01_source.json
# ---------------------------------------------------------------------------


class SourceDocument(StrictModel):
    """Contrato de `runs/{job_id}/01_source.json`."""

    source_type: SourceType
    source_id: NonBlankStr
    url: NonBlankStr | None = None
    title: NonBlankStr
    raw_text: NonBlankStr
    subreddit: NonBlankStr | None = None
    score: int | None = None
    fetched_at: datetime

    @model_validator(mode="after")
    def _validate_reddit_fields(self) -> SourceDocument:
        if self.source_type == "reddit":
            if self.url is None:
                raise ValueError("`url` es obligatorio cuando `source_type` es 'reddit'.")
            if self.subreddit is None:
                raise ValueError("`subreddit` es obligatorio cuando `source_type` es 'reddit'.")
        return self


# ---------------------------------------------------------------------------
# 02a_historical_card.json, 02a_blueprint.json, 02a_blocks_progress.json y 02b_script_qa.json
# ---------------------------------------------------------------------------


class FactSheetEntity(StrictModel):
    """Entidad verificada en el fact sheet del blueprint."""

    name: NonBlankStr
    type: FactSheetEntityType
    verified_role_or_detail: NonBlankStr


_ISO_PLACEHOLDER_JAN1_RE = re.compile(r"^(\d{4})-01-01$")
_ISO_YEAR_MONTH_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])(?:-00)?$")
_MONTH_NAMES_EN: dict[str, str] = {
    "01": "JANUARY",
    "02": "FEBRUARY",
    "03": "MARCH",
    "04": "APRIL",
    "05": "MAY",
    "06": "JUNE",
    "07": "JULY",
    "08": "AUGUST",
    "09": "SEPTEMBER",
    "10": "OCTOBER",
    "11": "NOVEMBER",
    "12": "DECEMBER",
}


def sanitize_placeholder_date(value: str) -> str:
    """Elimina fechas placeholder `YYYY-01-01` y normaliza `YYYY-MM` a `MONTH YYYY`."""
    cleaned = value.strip()
    m_jan1 = _ISO_PLACEHOLDER_JAN1_RE.match(cleaned)
    if m_jan1:
        return m_jan1.group(1)
    m_ym = _ISO_YEAR_MONTH_RE.match(cleaned)
    if m_ym:
        month_name = _MONTH_NAMES_EN.get(m_ym.group(2), m_ym.group(2))
        return f"{month_name} {m_ym.group(1)}"
    return cleaned


class FactSheetDate(StrictModel):
    """Fecha clave verificada en el fact sheet del blueprint."""

    date: NonBlankStr
    event: NonBlankStr

    @field_validator("date")
    @classmethod
    def _normalize_date(cls, value: str) -> str:
        return sanitize_placeholder_date(value)


class FactPack(StrictModel):
    """Paquete de grounding externo verificado previo al outline (`runs/{job_id}/02a_fact_pack.json`)."""

    topic: NonBlankStr
    source_title: NonBlankStr | None = None
    source_url: NonBlankStr | None = None
    verified_summary: NonBlankStr
    verified_timeline: list[FactSheetDate] = Field(default_factory=list)
    verified_entities: list[NonBlankStr] = Field(default_factory=list)
    key_facts: list[NonBlankStr] = Field(default_factory=list)
    verified_quotes: list[NonBlankStr] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class HistoricalCard(StrictModel):
    """Ficha histórica liviana y fact sheet previo al guion (`runs/{job_id}/02a_historical_card.json`)."""

    exact_period: NonBlankStr
    thumbnail_date_label: NonBlankStr
    specific_location: NonBlankStr
    verifiable_facts: list[NonBlankStr] = Field(min_length=1)
    period_material_vocabulary: list[NonBlankStr] = Field(min_length=1)
    anachronisms_to_avoid: list[NonBlankStr] = Field(default_factory=list)
    real_entities: list[FactSheetEntity] = Field(default_factory=list)
    key_dates: list[FactSheetDate] = Field(default_factory=list)
    verified_quotes: list[NonBlankStr] = Field(default_factory=list)
    legend_or_unconfirmed: list[NonBlankStr] = Field(default_factory=list)
    canonical_subject: NonBlankStr | None = None
    real_year: NonBlankStr | None = None
    real_location: NonBlankStr | None = None
    setting_type: NonBlankStr | None = None
    key_people: list[NonBlankStr] = Field(default_factory=list)
    verified_timeline: list[FactSheetDate] = Field(default_factory=list)
    core_mysteries: list[NonBlankStr] = Field(default_factory=list)
    forbidden_tangents: list[NonBlankStr] = Field(default_factory=list)

    @field_validator("exact_period", "thumbnail_date_label")
    @classmethod
    def _sanitize_period_fields(cls, value: str) -> str:
        return sanitize_placeholder_date(value)

    @field_validator("real_year")
    @classmethod
    def _sanitize_real_year(cls, value: str | None) -> str | None:
        return sanitize_placeholder_date(value) if value is not None else None


class FactSheet(StrictModel):
    """Ficha de hechos verificados que actúa como fuente de verdad (`02a_fact_sheet.json` y `blueprint.fact_sheet`)."""

    canonical_subject: NonBlankStr | None = None
    real_year: NonBlankStr | None = None
    real_location: NonBlankStr | None = None
    setting_type: NonBlankStr | None = None
    exact_location: NonBlankStr | None = None
    key_people: list[NonBlankStr] = Field(default_factory=list)
    entities: list[FactSheetEntity] = Field(default_factory=list)
    verified_timeline: list[FactSheetDate] = Field(default_factory=list)
    key_dates: list[FactSheetDate] = Field(default_factory=list)
    confirmed_facts: list[NonBlankStr] = Field(default_factory=list)
    core_mysteries: list[NonBlankStr] = Field(default_factory=list)
    forbidden_tangents: list[NonBlankStr] = Field(default_factory=list)
    verified_quotes: list[NonBlankStr] = Field(default_factory=list)
    disputed_or_unknown: list[NonBlankStr] = Field(default_factory=list)

    @field_validator("real_year")
    @classmethod
    def _sanitize_fs_real_year(cls, value: str | None) -> str | None:
        return sanitize_placeholder_date(value) if value is not None else None


class EnvironmentLock(StrictModel):
    """Bloqueo ambiental explícito para mantener coherencia de clima, luz, cielo y sonido."""

    time_of_day: TimeOfDayLock
    weather: NonBlankStr
    sky_visible: bool
    ambient_sound_profile: NonBlankStr


class SleepSceneBible(StrictModel):
    """Contrato de estado fijo por episodio para `sleep_history` (`runs/{job_id}/02a_sleep_scene_bible.json`)."""

    historical_setting: NonBlankStr
    time_of_day: TimeOfDayLock
    location_progression: list[NonBlankStr] = Field(min_length=3, max_length=4)
    sensory_palette: list[NonBlankStr] = Field(min_length=1)
    language: LanguageCode = "en"


class SleepWorldState(StrictModel):
    """Estado espacial y físico persistente pasado de la escena N a la escena N+1 en `sleep_history`."""

    current_location: NonBlankStr
    current_posture: NonBlankStr | None = None
    active_light_source: NonBlankStr | None = None
    used_sensory_motifs: list[NonBlankStr] = Field(default_factory=list)
    clothing_worn: NonBlankStr
    time_of_night: NonBlankStr
    weather: NonBlankStr
    lighting: NonBlankStr
    last_physical_position: NonBlankStr

    @model_validator(mode="after")
    def _sync_spatial_aliases(self) -> SleepWorldState:
        if self.current_posture is None:
            self.current_posture = self.last_physical_position
        if self.active_light_source is None:
            self.active_light_source = self.lighting
        return self


class StoryBibleTimelineEntry(StrictModel):
    """Hito cronológico canónico dentro de `StoryBible` con fecha ISO exacta y 1 frase corta."""

    date: NonBlankStr
    event: NonBlankStr

    @field_validator("date")
    @classmethod
    def _normalize_iso_date(cls, value: str) -> str:
        return sanitize_placeholder_date(value)


class StoryBibleVerifiedFactGroup(StrictModel):
    """Bloque de hechos verificados agrupados por evento o expedición para evitar mezclar listas/tripulaciones."""

    event_or_expedition: NonBlankStr
    date_range: NonBlankStr | None = None
    people: list[NonBlankStr] = Field(default_factory=list)
    places_and_ships: list[NonBlankStr] = Field(default_factory=list)
    confirmed_facts: list[NonBlankStr] = Field(default_factory=list)


class StoryBibleSceneOutlineItem(StrictModel):
    """Plan explícito escena por escena dentro de `StoryBible`."""

    scene_index: int = Field(ge=1)
    scene_title: NonBlankStr
    narrative_focus: NonBlankStr
    time_window: NonBlankStr | None = None
    events_covered: list[NonBlankStr] = Field(default_factory=list)
    do_not_cover_yet: list[NonBlankStr] = Field(default_factory=list)
    primary_milestone_date: NonBlankStr | None = None
    primary_milestone: NonBlankStr | None = None
    is_flashback: bool = False
    allow_overview: bool = False
    parallel_era: bool = False
    is_parallel_thread: bool = False
    is_epilogue: bool = False
    open_end: bool = False

    @field_validator("events_covered", "do_not_cover_yet", mode="before")
    @classmethod
    def _drop_blank_optional_list_items(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [item for item in value if not (isinstance(item, str) and not item.strip())]
        return value

    @field_validator("primary_milestone_date")
    @classmethod
    def _normalize_milestone_date(cls, value: str | None) -> str | None:
        return sanitize_placeholder_date(value) if value is not None else None


class CastEntity(StrictModel):
    """Fila de la tabla de entidades de `CastBible`: una persona o empresa con un único rol en la historia."""

    name: NonBlankStr
    role: Literal["protagonista", "antagonista", "empleador", "cliente", "tercero"]


class CastBible(StrictModel):
    """Ficha compacta de continuidad de elenco y roles para `confesiones_venganza` (`runs/{job_id}/02a_cast_bible.json`)."""

    protagonist_name: NonBlankStr | None = None
    protagonist_gender: Literal["F", "M"] | None = None
    narrator_gender: Literal["male", "female"]
    narrator_role: NonBlankStr
    antagonist_name: NonBlankStr
    antagonist_gender: Literal["F", "M"] | None = None
    antagonist_relation: NonBlankStr
    supporting_characters: list[NonBlankStr] = Field(default_factory=list, max_length=4)
    core_asset_or_conflict: NonBlankStr
    entities: list[CastEntity] = Field(default_factory=list, max_length=12)
    scene_beats: list[NonBlankStr] = Field(default_factory=list)


class StoryBible(StrictModel):
    """Single Source of Truth bloqueada previa a la redacción de escenas (`runs/{job_id}/02a_story_bible.json`)."""

    canonical_subject: NonBlankStr
    canonical_location: NonBlankStr
    canonical_timeframe: NonBlankStr
    verified_timeline: list[StoryBibleTimelineEntry] = Field(min_length=1)
    canonical_entities: list[NonBlankStr] = Field(min_length=1)
    verified_facts: list[StoryBibleVerifiedFactGroup] = Field(default_factory=list)
    scene_outline: list[StoryBibleSceneOutlineItem] = Field(min_length=1)


class SceneRegenerationOutput(StrictModel):
    """Salida JSON estructurada al regenerar una sola escena que falló el QA contra `StoryBible` o `VISUAL_PAYLOAD_VALIDATION`."""

    narration_text: NonBlankStr
    chapter_title: NonBlankStr | None = None
    visual_prompt: NonBlankStr | None = None
    evidence_bullets: list[NonBlankStr] | None = None
    primary_year: NonBlankStr | None = None
    date_label: NonBlankStr | None = None


class ContemporarySceneRegenerationOutput(StrictModel):
    """Salida JSON contemporánea minimalista para regenerar una escena en `confesiones_venganza` (sin campos de fechas/años)."""

    narration_text: NonBlankStr
    chapter_title: NonBlankStr | None = None
    visual_prompt: NonBlankStr | None = None


class ConfessionLeads(StrictModel):
    """Protagonista y antagonista de `confesiones_venganza`, con su género, fijados en el outline."""

    protagonist_name: NonBlankStr
    protagonist_gender: Literal["F", "M"]
    antagonist_name: NonBlankStr
    antagonist_gender: Literal["F", "M"]


class ContemporaryOutlineBlock(StrictModel):
    """Plan de bloque contemporáneo sin campos históricos para `confesiones_venganza`."""

    block_index: int = Field(ge=1)
    title: NonBlankStr
    target_words: int = Field(ge=50)
    purpose: BlockPurpose
    time_anchor: NonBlankStr | None = None
    beats: list[NonBlankStr] = Field(min_length=1)
    exclusive_facts: list[NonBlankStr] = Field(default_factory=list)
    foreshadowing_clues: list[NonBlankStr] = Field(default_factory=list)
    do_not_reveal_yet: list[NonBlankStr] = Field(default_factory=list)


class ContemporaryConfessionOutline(ConfessionLeads):
    """Outline JSON contemporáneo minimalista para `confesiones_venganza` (sin Story Bible histórica ni campos de años/época).

    Los campos de `ConfessionLeads` van primero: el modelo decide nombres y género antes de escribir el título.
    """

    working_topic: NonBlankStr
    premise_archetype: NonBlankStr | None = None
    setting: NonBlankStr
    core_angle: NonBlankStr
    characters: list[NonBlankStr] = Field(min_length=1)
    relationship: NonBlankStr
    conflict: NonBlankStr
    timeline: list[NonBlankStr] = Field(default_factory=list)
    relative_timeline: list[NonBlankStr] = Field(default_factory=list)
    modern_props: list[NonBlankStr] = Field(default_factory=list)
    visual_anchors: list[NonBlankStr] = Field(min_length=1)
    blocks: list[ContemporaryOutlineBlock] = Field(min_length=1)


class BlueprintBlock(StrictModel):
    """Plan de un bloque narrativo dentro de `ScriptBlueprint`."""

    block_index: int = Field(ge=1)
    title: NonBlankStr
    target_words: int = Field(ge=50)
    purpose: BlockPurpose
    beats: list[NonBlankStr] = Field(min_length=1)
    exclusive_facts: list[NonBlankStr] = Field(default_factory=list)
    do_not_reveal_yet: list[NonBlankStr] = Field(default_factory=list)
    visual_mood: NonBlankStr | None = None
    is_flashback: bool = False

    @field_validator("exclusive_facts", "do_not_reveal_yet", mode="before")
    @classmethod
    def _drop_blank_block_list_items(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [item for item in value if not (isinstance(item, str) and not item.strip())]
        return value


class ScriptBlueprint(StrictModel):
    """Contrato de `runs/{job_id}/02a_blueprint.json`."""

    working_topic: NonBlankStr
    era_and_setting: NonBlankStr
    environment: NonBlankStr | None = None
    environment_lock: EnvironmentLock | None = None
    sleep_scene_bible: SleepSceneBible | None = None
    story_bible: StoryBible | None = None
    confession_leads: ConfessionLeads | None = None
    cast_bible: CastBible | None = None
    core_angle: NonBlankStr
    tone_profile: ToneProfile
    fact_sheet: FactSheet
    visual_anchors: list[NonBlankStr] = Field(min_length=1)
    blocks: list[BlueprintBlock] = Field(min_length=1)


class ContemporaryBlockWriterOutput(StrictModel):
    """Salida JSON por bloque en `confesiones_venganza` (sin tarjetas de evidencia ni estado físico de sueño)."""

    narration_text: NonBlankStr
    updated_rolling_summary: NonBlankStr
    updated_active_props_and_setting: NonBlankStr
    new_facts_or_names_introduced: list[str] = Field(default_factory=list)
    used_imagery: list[str] = Field(default_factory=list)


class BlockWriterOutput(ContemporaryBlockWriterOutput):
    """Salida JSON estructurada por bloque generada por `01b_block_writer.md`."""

    evidence_bullets: list[NonBlankStr] = Field(default_factory=list)
    world_state: SleepWorldState | None = None


class GeneratedBlockRecord(StrictModel):
    """Registro persistido de un bloque ya redactado para reanudación incremental."""

    block_index: int = Field(ge=1)
    title: NonBlankStr
    purpose: BlockPurpose
    narration_text: NonBlankStr
    updated_rolling_summary: NonBlankStr
    updated_active_props_and_setting: NonBlankStr
    new_facts_or_names_introduced: list[str] = Field(default_factory=list)
    used_imagery: list[str] = Field(default_factory=list)
    evidence_bullets: list[NonBlankStr] = Field(default_factory=list)
    world_state: SleepWorldState | None = None


class BlocksProgressDocument(StrictModel):
    """Contrato de `runs/{job_id}/02a_blocks_progress.json` para reanudar Paso 2."""

    blocks: list[GeneratedBlockRecord] = Field(default_factory=list)


class ScriptQAIssue(StrictModel):
    """Hallazgo individual de auditoría de continuidad o verificación de hechos."""

    block_index: int = Field(ge=1)
    type: QAIssueType
    quote: NonBlankStr
    fix_instruction: NonBlankStr


class ScriptQAReport(StrictModel):
    """Contrato de `runs/{job_id}/02b_script_qa.json`."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    passed: bool = Field(alias="pass")
    severity: QASeverity
    issues: list[ScriptQAIssue] = Field(default_factory=list)
    blocks_to_regenerate: list[int] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 02_script.json
# ---------------------------------------------------------------------------


class Scene(StrictModel):
    """Escena individual dentro de `ScriptDocument`."""

    scene_id: int = Field(ge=1)
    chapter_title: NonBlankStr | None = None
    narration_text: NonBlankStr
    visual_prompt: NonBlankStr
    mood: NonBlankStr
    environment: NonBlankStr | None = None
    pause_after_ms: int = Field(default=600, ge=0)
    evidence_bullets: list[NonBlankStr] = Field(default_factory=list)
    primary_year: NonBlankStr | None = None
    date_label: NonBlankStr | None = None


class ScriptDocument(StrictModel):
    """Contrato de `runs/{job_id}/02_script.json`."""

    job_id: NonBlankStr
    channel_id: NonBlankStr
    title: NonBlankStr
    language: LanguageCode
    target_duration_sec: int = Field(gt=0)
    scenes: list[Scene] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_scene_ids(self) -> ScriptDocument:
        ids = [scene.scene_id for scene in self.scenes]
        expected = list(range(1, len(ids) + 1))
        if ids != expected:
            raise ValueError(
                f"Los `scene_id` deben ser únicos, crecientes y secuenciales desde 1 ({expected}); recibido: {ids}."
            )
        return self


# ---------------------------------------------------------------------------
# 03_audio_manifest.json
# ---------------------------------------------------------------------------


class SceneTiming(StrictModel):
    """Intervalo de tiempo en milisegundos de una escena en el audio."""

    scene_id: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_range(self) -> SceneTiming:
        if self.end_ms <= self.start_ms:
            raise ValueError("`end_ms` debe ser estrictamente mayor que `start_ms`.")
        return self


class AudioManifest(StrictModel):
    """Contrato de `runs/{job_id}/03_audio_manifest.json`."""

    voice_clean_path: NonBlankStr
    master_audio_path: NonBlankStr
    duration_sec: float = Field(gt=0)
    lufs_measured: float = Field(le=0.0)
    selected_music_file: NonBlankStr | None = None
    title_intro_end_ms: int | None = Field(default=None, ge=0)
    hook_end_sec: float | None = Field(default=None, ge=0.0)
    update_timestamps: list[tuple[float, float]] = Field(default_factory=list)
    scene_timings: list[SceneTiming] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_timings(self) -> AudioManifest:
        for prev, curr in zip(self.scene_timings, self.scene_timings[1:]):
            if curr.scene_id <= prev.scene_id:
                raise ValueError("Los `scene_id` en `scene_timings` deben ser únicos y estrictamente crecientes.")
            if curr.start_ms < prev.end_ms:
                raise ValueError("Los intervalos en `scene_timings` no pueden solaparse.")
        return self


# ---------------------------------------------------------------------------
# 04_timestamps.json
# ---------------------------------------------------------------------------


class WordTimestamp(StrictModel):
    """Palabra alineada temporalmente."""

    word: NonBlankStr
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    probability: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_range(self) -> WordTimestamp:
        if self.end_ms < self.start_ms:
            raise ValueError("`end_ms` no puede ser menor que `start_ms`.")
        return self


class TimestampsDocument(StrictModel):
    """Contrato de `runs/{job_id}/04_timestamps.json`."""

    language: LanguageCode
    words: list[WordTimestamp] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_monotonic_words(self) -> TimestampsDocument:
        for prev, curr in zip(self.words, self.words[1:]):
            if curr.start_ms < prev.start_ms:
                raise ValueError("Los `start_ms` en `words` deben ser monótonos no decrecientes.")
        return self


# ---------------------------------------------------------------------------
# 05_video_manifest.json
# ---------------------------------------------------------------------------


class VideoManifest(StrictModel):
    """Contrato de `runs/{job_id}/05_video_manifest.json`."""

    output_path: NonBlankStr
    resolution: ResolutionStr
    fps: int = Field(ge=1, le=120)
    duration_sec: float = Field(gt=0)
    encoder_used: NonBlankStr
    visual_mode: VisualMode


# ---------------------------------------------------------------------------
# 06_metadata.json
# ---------------------------------------------------------------------------


class Chapter(StrictModel):
    """Capítulo de YouTube."""

    start_sec: int = Field(ge=0)
    title: NonBlankStr


class ThumbnailParams(StrictModel):
    """Parámetros interactivos usados para renderizar la miniatura en Thumbnail Studio."""

    template_id: NonBlankStr
    subtitle_badge: str = ""
    accent_color: HexColorStr
    background_path: NonBlankStr


class ThumbnailVariantMeta(StrictModel):
    """Metadatos de una variante de miniatura generada automáticamente en Etapa 04."""

    index: int = Field(ge=0)
    label: NonBlankStr
    path: NonBlankStr
    hook_text: NonBlankStr
    template_id: NonBlankStr
    accent_color: HexColorStr
    background_path: NonBlankStr | None = None


class MetadataDocument(StrictModel):
    """Contrato de `runs/{job_id}/06_metadata.json`."""

    title_options: list[NonBlankStr] = Field(min_length=5, max_length=5)
    selected_title_index: int = Field(ge=0, le=4)
    description: NonBlankStr
    chapters: list[Chapter] = Field(default_factory=list)
    tags: list[NonBlankStr] = Field(default_factory=list)
    thumbnail_eyebrow: NonBlankStr | None = None
    thumbnail_hook: NonBlankStr | None = None
    thumbnail_highlight_span: NonBlankStr | None = None
    thumbnail_hooks: list[NonBlankStr] = Field(default_factory=list)
    thumbnail_anchor_entities: list[NonBlankStr] = Field(default_factory=list)
    thumbnail_bg_prompt: NonBlankStr | None = None
    thumbnail_path: NonBlankStr
    thumbnail_params: ThumbnailParams | None = None
    thumbnail_variants: list[ThumbnailVariantMeta] = Field(default_factory=list)
    selected_thumbnail_index: int = Field(default=0, ge=0)
    selected_music_file: NonBlankStr | None = None
    youtube_video_id: NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_chapters(self) -> MetadataDocument:
        if self.chapters:
            if self.chapters[0].start_sec != 0:
                raise ValueError("El primer capítulo debe comenzar en `start_sec == 0`.")
            for prev, curr in zip(self.chapters, self.chapters[1:]):
                if curr.start_sec <= prev.start_sec:
                    raise ValueError("Los `start_sec` de `chapters` deben ser estrictamente crecientes.")
        if self.thumbnail_variants and self.selected_thumbnail_index >= len(self.thumbnail_variants):
            raise ValueError(
                "`selected_thumbnail_index` está fuera de rango para `thumbnail_variants`."
            )
        return self


# ---------------------------------------------------------------------------
# channels/{channel_id}.yaml
# ---------------------------------------------------------------------------


class SourceConfig(StrictModel):
    """Configuración de fuente de historias de un canal."""

    type: SourceType
    subreddits: list[NonBlankStr] = Field(default_factory=list)
    min_score: int = Field(default=0, ge=0)
    min_words: int = Field(default=0, ge=0)
    max_age_days: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_subreddits(self) -> SourceConfig:
        if self.type == "reddit" and not self.subreddits:
            raise ValueError("`subreddits` no puede estar vacío cuando `type` es 'reddit'.")
        return self


class LLMConfig(StrictModel):
    """Configuración del proveedor LLM de un canal."""

    provider: NonBlankStr
    model: NonBlankStr | None = None
    structured_model: NonBlankStr | None = None
    prose_model: NonBlankStr | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    num_ctx: int | None = Field(default=None, ge=1024)


class ScriptConfig(StrictModel):
    """Configuración opcional de duración, extensión, segmentación y filtros QA del guion."""

    target_duration_sec: int | None = Field(default=None, gt=0)
    target_words: int | None = Field(default=None, ge=1)
    wpm: float | None = Field(default=None, gt=0.0, le=300.0)
    min_words: int | None = Field(default=None, ge=1)
    max_words: int | None = Field(default=None, ge=1)
    min_scenes: int | None = Field(default=None, ge=1)
    max_scenes: int | None = Field(default=None, ge=1)
    banned_cliches: list[str] = Field(default_factory=list)
    banned_names: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    forbidden_topics: list[str] = Field(default_factory=list)
    max_same_starter_ratio: float = Field(default=0.4, ge=0.0, le=1.0)
    min_dialogue_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    narrative_tense: NarrativeTense | None = None
    pov_mode: SleepPOVMode | None = None
    disable_historical_anchors: bool = False

    @model_validator(mode="after")
    def _validate_ranges(self) -> ScriptConfig:
        if self.min_words is not None and self.max_words is not None and self.max_words < self.min_words:
            raise ValueError("`max_words` debe ser mayor o igual que `min_words`.")
        if self.target_words is not None:
            if self.min_words is not None and self.target_words < self.min_words:
                raise ValueError("`target_words` debe ser mayor o igual que `min_words`.")
            if self.max_words is not None and self.target_words > self.max_words:
                raise ValueError("`target_words` debe ser menor o igual que `max_words`.")
        if self.min_scenes is not None and self.max_scenes is not None and self.max_scenes < self.min_scenes:
            raise ValueError("`max_scenes` debe ser mayor o igual que `min_scenes`.")
        return self


class KokoroVoiceConfig(StrictModel):
    """Voz local (Kokoro ONNX) equivalente a la voz de Edge del canal: una voz simple o un blend ponderado."""

    voice: NonBlankStr | None = None
    voice_blend: dict[NonBlankStr, Annotated[float, Field(gt=0.0, le=1.0)]] = Field(default_factory=dict)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch_semitones: float = Field(default=0.0, ge=-3.0, le=3.0)
    lang_variant: Literal["es", "es-419"] | None = None
    pronunciation_overrides: dict[NonBlankStr, NonBlankStr] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_voice_source(self) -> KokoroVoiceConfig:
        if (self.voice is None) == (not self.voice_blend):
            raise ValueError("Definí exactamente uno: `voice` o `voice_blend`.")
        if self.voice_blend and len(self.voice_blend) < 2:
            raise ValueError("`voice_blend` necesita al menos 2 voces; para una sola usá `voice`.")
        return self

    @property
    def voice_spec(self) -> str:
        """ID de voz que entiende `KokoroTTSProvider` (`em_alex` o `blend:em_alex=0.65,im_nicola=0.35`)."""
        if self.voice is not None:
            return self.voice
        return "blend:" + ",".join(f"{name}={weight:g}" for name, weight in self.voice_blend.items())


DialogueEmotion = Literal["burlon", "frio", "enojado", "quebrado", "susurro"]
CharacterAge = Literal["joven", "adulto", "mayor"]


class SpeechProsody(StrictModel):
    """Ajuste relativo de una réplica. Edge TTS no acepta estilos SSML: solo velocidad, tono y volumen."""

    speed_factor: float = Field(default=1.0, ge=0.8, le=1.2)
    pitch_hz: int = Field(default=0, ge=-25, le=25)
    volume_pct: int = Field(default=0, ge=-40, le=40)


class GenderVoices(StrictModel):
    """Voces de un género: la del narrador y las de los personajes, en orden de asignación."""

    narrator: NonBlankStr
    secondary: list[NonBlankStr] = Field(min_length=1, max_length=6)
    kokoro: KokoroVoiceConfig | None = None
    kokoro_secondary: list[NonBlankStr] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def _validate_distinct_voices(self) -> GenderVoices:
        voices = [v.lower() for v in (self.narrator, *self.secondary)]
        local = [v.lower() for v in self.kokoro_secondary]
        if self.kokoro is not None:
            local.append(self.kokoro.voice_spec.lower())
        if len(set(voices)) != len(voices) or len(set(local)) != len(local):
            raise ValueError("Las voces secundarias deben ser distintas entre sí y de la del narrador.")
        return self


class TTSConfig(StrictModel):
    """Configuración del proveedor TTS de un canal."""

    provider: TTSProviderType = "kokoro"
    voice: NonBlankStr
    speed: float = Field(default=1.0, gt=0.25, le=4.0)
    pitch: str | None = Field(default=None, pattern=r"^[+-]\d{1,3}(?:Hz|st|%)$")
    voice_pool: list[NonBlankStr] = Field(default_factory=list, max_length=3)
    voice_rotation: VoiceRotationMode = "fixed"
    pacing_profile: TTSPacingProfile = "auto"
    sentence_pause_ms_range: tuple[int, int] | None = None
    paragraph_pause_ms_range: tuple[int, int] | None = None
    scene_pause_ms_range: tuple[int, int] | None = None
    emphasis_pause_ms_range: tuple[int, int] | None = None
    update_pause_ms_range: tuple[int, int] | None = None
    chunk_words_range: tuple[int, int] | None = None
    dialogue_speed_factor: float = Field(default=1.0, ge=0.85, le=1.15)
    kokoro: KokoroVoiceConfig | None = None
    punchline_pause_ms_range: tuple[int, int] | None = None
    voices_by_gender: dict[Literal["F", "M"], GenderVoices] = Field(default_factory=dict)
    emotion_prosody: dict[DialogueEmotion, SpeechProsody] = Field(default_factory=dict)
    age_prosody: dict[CharacterAge, SpeechProsody] = Field(default_factory=dict)
    pronunciation_overrides: dict[NonBlankStr, NonBlankStr] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_voice_pool(self) -> TTSConfig:
        cleaned = [v.strip() for v in self.voice_pool]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("`voice_pool` no puede contener voces duplicadas.")
        for field_name in (
            "sentence_pause_ms_range",
            "paragraph_pause_ms_range",
            "scene_pause_ms_range",
            "emphasis_pause_ms_range",
            "update_pause_ms_range",
            "punchline_pause_ms_range",
        ):
            pause_range = getattr(self, field_name)
            if pause_range is not None:
                low, high = pause_range
                if low < 0 or high < low or high > 10000:
                    raise ValueError(
                        f"`{field_name}` debe cumplir 0 <= min_ms <= max_ms <= 10000; recibido: {pause_range}."
                    )
        if self.chunk_words_range is not None:
            min_words, max_words = self.chunk_words_range
            if not 3 <= min_words < max_words <= 60:
                raise ValueError(
                    f"`chunk_words_range` debe cumplir 3 <= min < max <= 60; recibido: {self.chunk_words_range}."
                )
        if self.voices_by_gender and set(self.voices_by_gender) != {"F", "M"}:
            raise ValueError("`voices_by_gender` debe definir los dos géneros: `F` y `M`.")
        return self

    @property
    def uses_local_voice(self) -> bool:
        """`True` si el motor es Kokoro pero `voice` es de Edge: manda el bloque `kokoro` del canal.

        Una voz de Kokoro elegida a mano (por ejemplo, desde el Studio) tiene prioridad sobre el bloque.
        """
        return self.provider == "kokoro" and self.kokoro is not None and self.voice.lower().endswith("neural")

    @property
    def effective_voice(self) -> str:
        return self.kokoro.voice_spec if self.uses_local_voice and self.kokoro else self.voice

    @property
    def effective_speed(self) -> float:
        return self.kokoro.speed if self.uses_local_voice and self.kokoro else self.speed


class AudioConfig(StrictModel):
    """Configuración de mezcla y normalización de audio de un canal."""

    ambient_track: NonBlankStr | None = None
    ambient_db: float = Field(default=-24.0, le=0.0)
    target_lufs: float = Field(default=-16.0, ge=-36.0, le=0.0)
    target_voice_lufs: float | None = Field(default=None, ge=-36.0, le=0.0)
    music_gain_db_under_voice: float | None = Field(default=None, le=0.0)
    enable_ducking: bool = True
    voice_postprocess_profile: VoicePostProcessProfile = "auto"
    flatten_music_dynamics: bool | None = None
    ambient_bed_track: NonBlankStr | None = None
    ambient_bed_db: float = Field(default=-34.0, le=0.0)
    music_dir: NonBlankStr | None = None
    music_mode: MusicMode | None = "default"
    music_loop_crossfade_sec: float = Field(default=3.0, ge=0.0, le=10.0)
    enable_title_intro: bool = False
    enable_intro_cta: bool = False
    intro_cta_text: NonBlankStr | None = None
    enable_update_sfx: bool = False
    enable_card_sfx: bool = False
    dialogue_voice_shift: bool = False
    secondary_voice: NonBlankStr | None = None
    music_style_hint: NonBlankStr | None = None

    @property
    def effective_voice_lufs(self) -> float:
        return self.target_voice_lufs if self.target_voice_lufs is not None else self.target_lufs

    @property
    def effective_music_gain_db(self) -> float:
        return self.music_gain_db_under_voice if self.music_gain_db_under_voice is not None else self.ambient_db


class VideoQAConfig(StrictModel):
    """Umbrales configurables por canal para la verificación visual y técnica post-render."""

    enabled: bool = True
    min_mean_luma: float = Field(default=6.0, ge=0.0, le=255.0)
    min_std_luma: float = Field(default=4.5, ge=0.0, le=128.0)
    min_entropy: float = Field(default=2.2, ge=0.0, le=8.0)
    expect_intro_card: bool | None = None
    intro_min_mean_diff: float = Field(default=3.0, ge=0.0, le=255.0)
    intro_max_psnr: float = Field(default=34.0, ge=0.0, le=100.0)
    intro_center_min_std: float = Field(default=6.0, ge=0.0, le=128.0)
    intro_center_min_bright_ratio: float = Field(default=0.004, ge=0.0, le=1.0)
    motion_min_mean_diff: float = Field(default=1.2, ge=0.0, le=255.0)
    motion_max_psnr: float = Field(default=42.0, ge=0.0, le=100.0)
    subtitle_band_top_ratio: float = Field(default=0.72, ge=0.0, le=0.95)
    subtitle_band_bottom_ratio: float = Field(default=0.98, ge=0.05, le=1.0)
    subtitle_min_contrast_std: float = Field(default=12.0, ge=0.0, le=128.0)
    subtitle_min_bright_ratio: float = Field(default=0.003, ge=0.0, le=1.0)
    expected_video_codec: NonBlankStr = "h264"
    expected_lufs: float | None = Field(default=None, ge=-36.0, le=0.0)
    lufs_tolerance: float = Field(default=2.0, gt=0.0, le=12.0)
    fps_tolerance: float = Field(default=1.0, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _validate_subtitle_band(self) -> VideoQAConfig:
        if self.subtitle_band_bottom_ratio <= self.subtitle_band_top_ratio:
            raise ValueError("`subtitle_band_bottom_ratio` debe ser > `subtitle_band_top_ratio`.")
        return self


class VideoVisualQACheck(StrictModel):
    """Resultado individual de un check visual o técnico sobre un video renderizado."""

    name: NonBlankStr
    status: VisualQAStatus
    summary: NonBlankStr
    metrics: dict[str, Any] = Field(default_factory=dict)


class VideoVisualQAReport(StrictModel):
    """Contrato de `runs/{job_id}/05_visual_qa.json` generado tras renderizar o auditar un `.mp4`."""

    video_path: NonBlankStr
    channel_id: NonBlankStr | None = None
    channel_mode: ChannelMode | None = None
    status: VisualQAStatus
    duration_sec: float = Field(ge=0.0)
    elapsed_sec: float = Field(ge=0.0)
    sampled_timestamps_sec: list[float] = Field(default_factory=list)
    contact_sheet_path: NonBlankStr | None = None
    checks: list[VideoVisualQACheck] = Field(default_factory=list)
    checked_at: NonBlankStr = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class VisualConfig(StrictModel):
    """Configuración visual y de subtítulos de un canal."""

    mode: VisualMode
    resolution: ResolutionStr
    fps: int = Field(default=30, ge=1, le=120)
    subtitles_enabled: bool | None = None
    enable_subtitles: bool = True
    burn_subtitles: bool | None = None
    subtitle_style: NonBlankStr | None = None
    image_provider: NonBlankStr | None = None
    loop_asset: NonBlankStr | None = None
    fallback_loop_asset: NonBlankStr | None = None
    gameplay_backgrounds_dir: NonBlankStr | None = None
    gameplay_crop_margin_pct: float = Field(default=0.0, ge=0.0, le=0.15)
    intro_card_enabled: bool = False
    intro_card_theme: IntroCardTheme = "dark"
    rotation_clip_count: int | None = Field(default=None, ge=1, le=20)
    crossfade_sec: float = Field(default=1.5, ge=0.0, le=6.0)
    doc_segment_min_sec: float = Field(default=6.5, ge=3.0, le=18.0)
    doc_segment_max_sec: float = Field(default=10.0, ge=5.0, le=20.0)
    enable_doc_overlays: bool = True
    sleep_dim_start_sec: float = Field(default=300.0, ge=0.0)
    sleep_dim_end_sec: float = Field(default=600.0, ge=0.0)
    sleep_dim_max_opacity: float = Field(default=0.55, ge=0.0, le=0.9)
    qa: VideoQAConfig = Field(default_factory=VideoQAConfig)

    @property
    def should_burn_subtitles(self) -> bool:
        if self.subtitles_enabled is not None:
            return self.subtitles_enabled
        return self.burn_subtitles if self.burn_subtitles is not None else self.enable_subtitles

    @model_validator(mode="after")
    def _validate_image_provider(self) -> VisualConfig:
        if self.mode == "scenes" and self.image_provider is None:
            raise ValueError("`image_provider` es obligatorio cuando `mode` es 'scenes'.")
        if self.doc_segment_max_sec < self.doc_segment_min_sec:
            raise ValueError("`doc_segment_max_sec` debe ser >= `doc_segment_min_sec`.")
        if self.sleep_dim_end_sec < self.sleep_dim_start_sec:
            raise ValueError("`sleep_dim_end_sec` debe ser >= `sleep_dim_start_sec`.")
        return self


class PackagingConfig(StrictModel):
    """Configuración de empaquetado y branding de un canal."""

    thumbnail_template: NonBlankStr
    brand_colors: list[HexColorStr] = Field(min_length=1)
    default_tags: list[NonBlankStr] = Field(default_factory=list)


class ChannelConfig(StrictModel):
    """Contrato de `channels/{channel_id}.yaml`."""

    channel_id: Annotated[str, Field(pattern=CHANNEL_ID_PATTERN)]
    name: NonBlankStr
    tagline: NonBlankStr | None = None
    description: NonBlankStr | None = None
    expected_youtube_handle: NonBlankStr | None = None
    channel_mode: ChannelMode = "archive_documentary"
    language: LanguageCode
    niche: NonBlankStr
    source: SourceConfig
    script: ScriptConfig = Field(default_factory=ScriptConfig)
    llm: LLMConfig
    tts_provider: TTSProviderType | None = None
    tts: TTSConfig
    audio: AudioConfig
    visual: VisualConfig
    packaging: PackagingConfig

    @model_validator(mode="after")
    def _sync_tts_provider(self) -> ChannelConfig:
        if self.tts_provider is not None:
            self.tts.provider = self.tts_provider
        return self


# ---------------------------------------------------------------------------
# 00_job_config.json
# ---------------------------------------------------------------------------


def _utc_now_iso_str() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobRunConfig(StrictModel):
    """Contrato de `runs/{job_id}/00_job_config.json` con overrides por corrida."""

    job_id: NonBlankStr
    base_channel: NonBlankStr
    resolved_channel_config: ChannelConfig
    overrides: dict[str, Any] = Field(default_factory=dict)
    tts_provider: TTSProviderType | None = None
    source_mode: JobSourceMode = "channel_default"
    custom_topic: NonBlankStr | None = None
    custom_tone: NonBlankStr | None = None
    target_duration_minutes: float | None = Field(default=None, gt=0)
    target_words: int | None = Field(default=None, ge=1)
    pinned_reddit_post_id: NonBlankStr | None = None
    pinned_reddit_post: dict[str, Any] | None = None
    test_mode: bool = False
    pause_after_script: bool = False
    created_at: NonBlankStr = Field(default_factory=_utc_now_iso_str)

    @field_validator("created_at")
    @classmethod
    def _validate_created_at_iso(cls, value: str) -> str:
        raw = value.strip()
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError("`created_at` debe ser una fecha/hora válida en formato ISO-8601.") from exc
        return raw

    @field_validator("pinned_reddit_post")
    @classmethod
    def _validate_pinned_reddit_post(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        title = value.get("title")
        selftext = value.get("selftext")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("`pinned_reddit_post.title` debe ser una cadena no vacía.")
        if not isinstance(selftext, str) or not selftext.strip():
            raise ValueError("`pinned_reddit_post.selftext` debe ser una cadena no vacía.")
        return value

    @model_validator(mode="after")
    def _sync_job_tts_provider(self) -> JobRunConfig:
        if self.tts_provider is not None:
            self.resolved_channel_config.tts.provider = self.tts_provider
            self.resolved_channel_config.tts_provider = self.tts_provider
        return self


# ---------------------------------------------------------------------------
# stage_status.json — Checkpointing verificable por etapa
# ---------------------------------------------------------------------------


class StageCheckpointEntry(StrictModel):
    """Estado verificable de una etapa individual dentro de `stage_status.json`."""

    stage: StageName
    status: StageCheckpointStatus
    input_hash: NonBlankStr
    input_components: dict[NonBlankStr, NonBlankStr] = Field(default_factory=dict)
    output_files: list[NonBlankStr] = Field(default_factory=list)
    updated_at: NonBlankStr = Field(default_factory=_utc_now_iso_str)
    error: str | None = None

    @field_validator("updated_at")
    @classmethod
    def _validate_updated_at_iso(cls, value: str) -> str:
        raw = value.strip()
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError("`updated_at` debe ser una fecha/hora válida en formato ISO-8601.") from exc
        return raw


class StageStatusDocument(StrictModel):
    """Contrato de `runs/{job_id}/stage_status.json` con hashes de inputs por etapa."""

    job_id: NonBlankStr
    channel_id: NonBlankStr
    stages: dict[StageName, StageCheckpointEntry] = Field(default_factory=dict)
    updated_at: NonBlankStr = Field(default_factory=_utc_now_iso_str)

    @field_validator("updated_at")
    @classmethod
    def _validate_doc_updated_at_iso(cls, value: str) -> str:
        raw = value.strip()
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError("`updated_at` debe ser una fecha/hora válida en formato ISO-8601.") from exc
        return raw


# ---------------------------------------------------------------------------
# Helpers de persistencia JSON
# ---------------------------------------------------------------------------


def save_json_model(model: BaseModel, path: str | Path) -> Path:
    """Guarda un modelo Pydantic como JSON UTF-8 formateado de forma atómica."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = f"{model.model_dump_json(indent=2, by_alias=True)}\n"

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_json_model(model_cls: type[T], path: str | Path) -> T:
    """Carga y valida un archivo JSON UTF-8 contra un modelo Pydantic."""
    target = Path(path)
    return model_cls.model_validate_json(target.read_text(encoding="utf-8"))
