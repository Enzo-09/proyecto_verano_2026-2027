"""Generador de metadatos y capítulos reales para `06_metadata.json`.

Calcula los capítulos cruzando `02_script.json` (`chapter_title`) con
`03_audio_manifest.json` (`start_ms`) sin inventar timestamps, invoca a
`LLMProvider` usando el prompt externo `prompts/packaging_metadata.md` con
validación Pydantic estricta, persiste `06_metadata.json` y acumula el costo
estimado en SQLite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, Field, ValidationError, model_validator

from src.db import create_job, get_job, init_db, update_job_stage
from src.models import (
    AudioManifest,
    ChannelConfig,
    Chapter,
    MetadataDocument,
    NonBlankStr,
    ScriptDocument,
    StrictModel,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, OpenAICompatibleLLM
from src.utils import get_logger, load_effective_channel_config

SCRIPT_FILENAME = "02_script.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
METADATA_FILENAME = "06_metadata.json"
DEFAULT_THUMBNAIL_FILENAME = "thumbnail.png"
PROMPT_PACKAGING_METADATA = "packaging_metadata.md"

DEFAULT_AUTO_CHAPTER_INTERVAL_SEC = 300
MIN_HOOK_WORDS = 2
MAX_HOOK_WORDS = 4
EXPECTED_THUMBNAIL_HOOKS = 3
DEFAULT_MAX_TAGS = 15
MAX_METADATA_SCRIPT_CHARS = 8000
DEFAULT_METADATA_MAX_TOKENS = 2048
DEFAULT_METADATA_TIMEOUT_SEC = 180.0

_FALLBACK_HOOKS_EN: tuple[str, ...] = (
    "WHAT REALLY HAPPENED",
    "DO NOT LOOK",
    "THE HIDDEN TRUTH",
)
_FALLBACK_HOOKS_ES: tuple[str, ...] = (
    "QUÉ PASÓ REALMENTE",
    "NO MIRES ATRÁS",
    "LA VERDAD OCULTA",
)

_TIMESTAMP_LINE_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?\s+\S")
_CHAPTER_HEADER_RE = re.compile(r"^(?:chapters|capítulos|capitulos)\s*:?\s*$", re.IGNORECASE)
_ENCLOSING_QUOTES = "\"'“”‘’"
_TRAILING_HOOK_PUNCT = ".,;:!?…—–-"
_TRAILING_CONNECTORS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "from",
        "by",
        "and",
        "or",
        "but",
        "if",
        "as",
        "that",
        "when",
        "while",
        "de",
        "del",
        "la",
        "el",
        "los",
        "las",
        "un",
        "una",
        "en",
        "con",
        "sin",
        "por",
        "para",
        "y",
        "o",
        "pero",
        "que",
        "si",
        "como",
        "cuando",
    }
)


def sanitize_thumbnail_hook(value: str) -> str:
    """Limpia puntuación final y recorta `thumbnail_hook` a un máximo de 4 palabras significativas."""
    cleaned = value.strip().strip(_ENCLOSING_QUOTES).strip()
    if not cleaned:
        return ""

    # Los modelos locales a veces devuelven slugs en snake_case (ej. "franklin_expedition").
    cleaned = re.sub(r"_+", " ", cleaned).strip()
    words = [tok for tok in cleaned.split() if any(ch.isalnum() for ch in tok)]
    if not words:
        return ""

    truncated = len(words) > MAX_HOOK_WORDS
    if truncated:
        words = words[:MAX_HOOK_WORDS]
        while (
            len(words) > MIN_HOOK_WORDS
            and words[-1].rstrip(_TRAILING_HOOK_PUNCT).casefold() in _TRAILING_CONNECTORS
        ):
            words.pop()

    words[-1] = words[-1].rstrip(_TRAILING_HOOK_PUNCT)
    result = " ".join(tok for tok in words if tok).rstrip(_TRAILING_HOOK_PUNCT).strip()
    return result


def _validate_thumbnail_hook(value: str) -> str:
    normalized_raw = re.sub(r"_+", " ", value.strip().strip(_ENCLOSING_QUOTES))
    raw_words = [
        tok
        for tok in normalized_raw.split()
        if any(ch.isalnum() for ch in tok)
    ]
    cleaned = sanitize_thumbnail_hook(value)
    if not cleaned:
        raise ValueError("`thumbnail_hook` no puede estar vacío.")
    word_count = len(cleaned.split(" "))
    if word_count < MIN_HOOK_WORDS:
        raise ValueError(
            f"`thumbnail_hook` debe tener entre {MIN_HOOK_WORDS} y {MAX_HOOK_WORDS} palabras "
            f"(recibido: {word_count})."
        )
    if len(raw_words) > MAX_HOOK_WORDS:
        get_logger(__name__).warning(
            "`thumbnail_hook` excedió %d palabras (%d); recortado a: %r",
            MAX_HOOK_WORDS,
            len(raw_words),
            cleaned,
        )
    return cleaned


ThumbnailHookStr = Annotated[str, AfterValidator(_validate_thumbnail_hook)]


def _is_valid_hook_length(cleaned: str) -> bool:
    if not cleaned:
        return False
    words = [tok for tok in cleaned.split(" ") if tok]
    return MIN_HOOK_WORDS <= len(words) <= MAX_HOOK_WORDS


def _hook_candidates_from_text(text: str) -> list[str]:
    """Extrae candidatos de hook cortos (2–4 palabras) a partir de un título o frase."""
    segments = re.split(r"[:—–\-|?!]+", text)
    candidates: list[str] = []
    for seg in (text, *segments):
        cleaned = sanitize_thumbnail_hook(seg)
        if _is_valid_hook_length(cleaned):
            candidates.append(cleaned.upper())
    return candidates


def normalize_thumbnail_hooks(
    raw_hooks: list[str] | tuple[str, ...],
    *,
    primary_hook: str | None = None,
    title_options: list[str] | None = None,
    story_title: str = "",
    language: str = "en",
    count: int = EXPECTED_THUMBNAIL_HOOKS,
) -> list[str]:
    """Sanitiza hooks con `sanitize_thumbnail_hook()` y garantiza exactamente `count` hooks únicos."""
    logger = get_logger(__name__)
    result: list[str] = []
    seen: set[str] = set()

    def _add(raw_value: str | None) -> bool:
        if not raw_value:
            return False
        cleaned = sanitize_thumbnail_hook(raw_value)
        if not _is_valid_hook_length(cleaned):
            return False
        key = cleaned.casefold()
        if key in seen:
            return False
        seen.add(key)
        result.append(cleaned)
        return len(result) >= count

    if primary_hook and not raw_hooks:
        _add(primary_hook)

    for candidate in raw_hooks:
        if _add(candidate):
            return result

    if primary_hook and len(result) < count:
        _add(primary_hook)

    if len(result) < count:
        logger.warning(
            "El LLM devolvió solo %d/%d `thumbnail_hooks` válidos; completando con fallback seguro.",
            len(result),
            count,
        )
        for title in (*(title_options or ()), story_title):
            for derived in _hook_candidates_from_text(title):
                if _add(derived):
                    return result

        defaults = _FALLBACK_HOOKS_EN if language.strip().lower().startswith("en") else _FALLBACK_HOOKS_ES
        for fallback in defaults:
            if _add(fallback):
                return result

    return result[:count]


class MetadataLLMOutput(StrictModel):
    """Schema Pydantic esperado como respuesta estructurada del LLM."""

    title_options: list[NonBlankStr] = Field(min_length=5, max_length=5)
    description: NonBlankStr
    tags: list[NonBlankStr] = Field(min_length=1)
    thumbnail_hooks: list[str] = Field(default_factory=list)
    thumbnail_hook: str | None = None

    @model_validator(mode="after")
    def _validate_and_sync_hooks(self) -> MetadataLLMOutput:
        cleaned_hooks: list[str] = []
        seen: set[str] = set()
        for raw in self.thumbnail_hooks:
            cleaned = sanitize_thumbnail_hook(raw)
            if _is_valid_hook_length(cleaned):
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    cleaned_hooks.append(cleaned)
                    if len(cleaned_hooks) >= EXPECTED_THUMBNAIL_HOOKS:
                        break

        if self.thumbnail_hook is not None:
            try:
                validated_primary = _validate_thumbnail_hook(self.thumbnail_hook)
            except ValueError as exc:
                if cleaned_hooks:
                    get_logger(__name__).warning(
                        "`thumbnail_hook` inválido (%r); usando primer hook válido de `thumbnail_hooks`: %r",
                        self.thumbnail_hook,
                        cleaned_hooks[0],
                    )
                    self.thumbnail_hook = cleaned_hooks[0]
                else:
                    raise exc
            else:
                self.thumbnail_hook = validated_primary
                if not cleaned_hooks:
                    cleaned_hooks = [validated_primary]
        else:
            if not cleaned_hooks:
                raise ValueError(
                    "Se requiere al menos un hook válido (2–4 palabras) en `thumbnail_hooks` o `thumbnail_hook`."
                )
            self.thumbnail_hook = cleaned_hooks[0]

        self.thumbnail_hooks = cleaned_hooks
        return self


@dataclass(slots=True)
class MetadataGenerationResult:
    """Resultado de ejecutar la generación de metadatos para un job."""

    job_id: str
    metadata: MetadataDocument
    metadata_path: Path
    chapters_formatted: list[str]
    skipped: bool
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


def format_timestamp(seconds: int | float) -> str:
    """Formatea segundos a `MM:SS` (< 1 h) o `H:MM:SS` (>= 1 h) según YouTube."""
    if seconds < 0:
        raise ValueError(f"El tiempo no puede ser negativo: {seconds}")
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _default_chapter_labels(language: str) -> tuple[str, str]:
    if language.strip().lower().startswith("en"):
        return "Introduction", "Part"
    return "Introducción", "Parte"


def compute_chapters(
    script: ScriptDocument,
    audio_manifest: AudioManifest,
    *,
    auto_interval_sec: int = DEFAULT_AUTO_CHAPTER_INTERVAL_SEC,
    intro_title: str | None = None,
    part_label: str | None = None,
) -> list[Chapter]:
    """Calcula capítulos reales desde `02_script.json` y `03_audio_manifest.json`.

    - Si existen escenas con `chapter_title` y timing asociado, las usa como
      inicio de capítulo.
    - Si no hay ningún `chapter_title`, genera capítulos automáticos cada
      `auto_interval_sec` segundos alineados al inicio de escena.
    - Siempre garantiza que el primer capítulo comience en `start_sec == 0` y
      que los `start_sec` sean estrictamente crecientes.
    """
    if auto_interval_sec <= 0:
        raise ValueError(f"`auto_interval_sec` debe ser positivo: {auto_interval_sec}")

    default_intro, default_part = _default_chapter_labels(script.language)
    resolved_intro = (intro_title or default_intro).strip()
    resolved_part = (part_label or default_part).strip()

    timing_by_scene = {timing.scene_id: timing for timing in audio_manifest.scene_timings}

    titled_chapters: list[Chapter] = []
    for scene in script.scenes:
        if not scene.chapter_title or not scene.chapter_title.strip():
            continue
        timing = timing_by_scene.get(scene.scene_id)
        if timing is None:
            continue
        start_sec = timing.start_ms // 1000
        title = scene.chapter_title.strip()
        if titled_chapters:
            if title.casefold() == titled_chapters[-1].title.casefold():
                continue
            if start_sec <= titled_chapters[-1].start_sec:
                continue
        titled_chapters.append(Chapter(start_sec=start_sec, title=title))

    if titled_chapters:
        if titled_chapters[0].start_sec != 0:
            titled_chapters.insert(0, Chapter(start_sec=0, title=resolved_intro))
        return titled_chapters

    auto_chapters = [Chapter(start_sec=0, title=resolved_intro)]
    last_start_sec = 0
    part_index = 2
    for timing in audio_manifest.scene_timings:
        start_sec = timing.start_ms // 1000
        if start_sec > last_start_sec and (start_sec - last_start_sec) >= auto_interval_sec:
            auto_chapters.append(Chapter(start_sec=start_sec, title=f"{resolved_part} {part_index}"))
            last_start_sec = start_sec
            part_index += 1
    return auto_chapters


def format_chapters_block(chapters: list[Chapter]) -> str:
    """Devuelve el bloque de capítulos con una línea por entrada (`00:00 Título`)."""
    return "\n".join(f"{format_timestamp(ch.start_sec)} {ch.title}" for ch in chapters)


def _strip_trailing_chapters(description: str) -> str:
    lines = description.strip().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    removed_timestamp = False
    while lines and _TIMESTAMP_LINE_RE.match(lines[-1].strip()):
        lines.pop()
        removed_timestamp = True

    if removed_timestamp:
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and _CHAPTER_HEADER_RE.match(lines[-1].strip()):
            lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()

    return "\n".join(lines).strip()


def build_description_with_chapters(
    raw_description: str,
    chapters: list[Chapter],
    *,
    language: str = "es",
) -> str:
    """Construye la descripción final anexando siempre el bloque exacto de capítulos."""
    body = _strip_trailing_chapters(raw_description)
    if not chapters:
        return body or raw_description.strip()
    header = "Chapters:" if language.strip().lower().startswith("en") else "Capítulos:"
    block = format_chapters_block(chapters)
    if not body:
        return f"{header}\n{block}"
    return f"{body}\n\n{header}\n{block}"


def merge_tags(
    llm_tags: list[str],
    default_tags: list[str],
    *,
    max_tags: int = DEFAULT_MAX_TAGS,
) -> list[str]:
    """Combina `default_tags` y `llm_tags` deduplicando sin distinguir mayúsculas."""
    merged: list[str] = []
    seen: set[str] = set()
    for raw_tag in (*default_tags, *llm_tags):
        cleaned = raw_tag.strip().lstrip("#").strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(cleaned)
        if max_tags > 0 and len(merged) >= max_tags:
            break
    return merged


def _render_prompt(prompts_dir: Path, filename: str, **variables: object) -> str:
    path = prompts_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt no encontrado: {path}")
    text = path.read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace(f"{{{{{key}}}}}", str(value))
    return text


def _format_script_for_prompt(
    script: ScriptDocument,
    *,
    max_chars: int = MAX_METADATA_SCRIPT_CHARS,
) -> str:
    parts: list[str] = []
    for scene in script.scenes:
        if scene.chapter_title and scene.chapter_title.strip():
            parts.append(f"### {scene.chapter_title.strip()}")
        parts.append(scene.narration_text.strip())
    full_text = "\n\n".join(parts)
    if max_chars <= 0 or len(full_text) <= max_chars:
        return full_text

    # Guiones largos (20-30 min) exceden el contexto útil de modelos locales si se envían completos.
    # Conservamos inicio (premisa), centro (giro) y final (clímax) respetando límites de palabra.
    sep = "\n\n[...]\n\n"
    usable = max(300, max_chars - 2 * len(sep))
    head_budget = int(usable * 0.45)
    mid_budget = int(usable * 0.20)
    tail_budget = usable - head_budget - mid_budget

    head = full_text[:head_budget].rsplit(" ", 1)[0].rstrip() or full_text[:head_budget]

    mid_center = len(full_text) // 2
    mid_start = max(head_budget, mid_center - mid_budget // 2)
    mid_end = min(len(full_text) - tail_budget, mid_start + mid_budget)
    mid_raw = full_text[mid_start:mid_end]
    if " " in mid_raw:
        mid_raw = mid_raw.split(" ", 1)[1]
    if " " in mid_raw:
        mid_raw = mid_raw.rsplit(" ", 1)[0]
    mid = mid_raw.strip()

    tail_raw = full_text[-tail_budget:]
    tail = (tail_raw.split(" ", 1)[1] if " " in tail_raw else tail_raw).lstrip()

    segments = [seg for seg in (head, mid, tail) if seg]
    truncated = sep.join(segments)
    get_logger(__name__).info(
        "Guion largo recortado para metadata LLM: %d -> %d caracteres (límite=%d).",
        len(full_text),
        len(truncated),
        max_chars,
    )
    return truncated


def generate_metadata(
    job_id: str,
    *,
    channel_cfg: ChannelConfig | None = None,
    force: bool = False,
    test_mode: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    prompts_dir: str | Path = "prompts",
    db_path: str | Path | None = None,
    llm: LLMProvider | None = None,
    thumbnail_path: str | Path | None = None,
    auto_interval_sec: int = DEFAULT_AUTO_CHAPTER_INTERVAL_SEC,
    max_tags: int = DEFAULT_MAX_TAGS,
) -> MetadataGenerationResult:
    """Genera y guarda `06_metadata.json` para `job_id`, acumulando costo en SQLite."""
    logger = get_logger(__name__)
    init_db(db_path)

    run_dir = Path(runs_dir) / job_id
    script_path = run_dir / SCRIPT_FILENAME
    audio_manifest_path = run_dir / AUDIO_MANIFEST_FILENAME
    metadata_path = run_dir / METADATA_FILENAME

    if not force and metadata_path.is_file():
        try:
            existing = load_json_model(MetadataDocument, metadata_path)
            logger.info(
                "Metadatos omitidos (idempotencia): %s ya existe y es válido.",
                metadata_path,
            )
            return MetadataGenerationResult(
                job_id=job_id,
                metadata=existing,
                metadata_path=metadata_path,
                chapters_formatted=[
                    f"{format_timestamp(ch.start_sec)} {ch.title}" for ch in existing.chapters
                ],
                skipped=True,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
            )
        except ValidationError as exc:
            logger.warning("`%s` existente es inválido; se regenerará: %s", metadata_path, exc)

    if not script_path.is_file():
        raise FileNotFoundError(f"Guion no encontrado: {script_path}. Ejecutá primero la etapa `script`.")
    if not audio_manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifiesto de audio no encontrado: {audio_manifest_path}. Ejecutá primero la etapa `audio`."
        )

    script = load_json_model(ScriptDocument, script_path)
    audio_manifest = load_json_model(AudioManifest, audio_manifest_path)
    resolved_channel = (
        channel_cfg
        or load_effective_channel_config(run_dir, script.channel_id, channels_dir=channels_dir)[0]
    )

    chapters = compute_chapters(script, audio_manifest, auto_interval_sec=auto_interval_sec)
    chapters_block = format_chapters_block(chapters)
    chapters_formatted = chapters_block.splitlines() if chapters_block else []

    default_tags_str = (
        ", ".join(resolved_channel.packaging.default_tags)
        if resolved_channel.packaging.default_tags
        else "(none)"
    )

    system_prompt = _render_prompt(
        Path(prompts_dir),
        PROMPT_PACKAGING_METADATA,
        channel_name=resolved_channel.name,
        niche=resolved_channel.niche,
        language=resolved_channel.language,
        story_title=script.title,
        duration_formatted=format_timestamp(audio_manifest.duration_sec),
        default_tags=default_tags_str,
        chapters_block=chapters_block,
        script_text=_format_script_for_prompt(script),
    )

    metadata_max_tokens = min(
        resolved_channel.llm.max_tokens or DEFAULT_METADATA_MAX_TOKENS,
        DEFAULT_METADATA_MAX_TOKENS,
    )
    provider = llm or OpenAICompatibleLLM(
        model=resolved_channel.llm.model,
        max_tokens=metadata_max_tokens,
        timeout=DEFAULT_METADATA_TIMEOUT_SEC,
    )
    logger.info("Job %s: generando metadatos de YouTube con LLM...", job_id)
    response = provider.generate(
        system=system_prompt,
        prompt="Return the MetadataLLMOutput JSON.",
        json_schema=MetadataLLMOutput,
        temperature=resolved_channel.llm.temperature,
        max_tokens=metadata_max_tokens,
    )

    raw_content: Any = response.content
    if isinstance(raw_content, MetadataLLMOutput):
        llm_output = raw_content
    else:
        llm_output = MetadataLLMOutput.model_validate(raw_content)

    final_description = build_description_with_chapters(
        llm_output.description,
        chapters,
        language=resolved_channel.language,
    )
    final_tags = merge_tags(
        llm_output.tags,
        resolved_channel.packaging.default_tags,
        max_tags=max_tags,
    )
    final_hooks = normalize_thumbnail_hooks(
        llm_output.thumbnail_hooks,
        primary_hook=llm_output.thumbnail_hook,
        title_options=llm_output.title_options,
        story_title=script.title,
        language=resolved_channel.language,
    )
    resolved_thumb = (
        str(thumbnail_path) if thumbnail_path is not None else str(run_dir / DEFAULT_THUMBNAIL_FILENAME)
    )

    metadata = MetadataDocument(
        title_options=[title.strip() for title in llm_output.title_options],
        selected_title_index=0,
        description=final_description,
        chapters=chapters,
        tags=final_tags,
        thumbnail_hook=final_hooks[0],
        thumbnail_hooks=final_hooks,
        thumbnail_path=resolved_thumb,
        selected_thumbnail_index=0,
        youtube_video_id=None,
    )
    save_json_model(metadata, metadata_path)

    call_cost = round(float(response.estimated_cost_usd), 8)
    existing_job = get_job(job_id, db_path=db_path)
    if existing_job is None:
        create_job(
            job_id,
            resolved_channel.channel_id,
            status="running",
            current_stage="04_package",
            test_mode=test_mode,
            estimated_cost_usd=call_cost,
            db_path=db_path,
        )
    else:
        previous_cost = float(existing_job.get("estimated_cost_usd") or 0.0)
        update_job_stage(
            job_id,
            estimated_cost_usd=round(previous_cost + call_cost, 8),
            db_path=db_path,
        )

    logger.info(
        "Metadatos generados: %s (job=%s, capitulos=%d, tags=%d, costo=$%.6f)",
        metadata_path,
        job_id,
        len(chapters),
        len(final_tags),
        call_cost,
    )

    return MetadataGenerationResult(
        job_id=job_id,
        metadata=metadata,
        metadata_path=metadata_path,
        chapters_formatted=chapters_formatted,
        skipped=False,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        estimated_cost_usd=call_cost,
    )
