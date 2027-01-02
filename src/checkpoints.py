"""Checkpointing verificable por etapa (`stage_status.json`) y soporte para `--resume-from`."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import (
    AudioConfig,
    ChannelConfig,
    JobRunConfig,
    StageCheckpointEntry,
    StageCheckpointStatus,
    StageName,
    StageStatusDocument,
    TTSConfig,
    load_json_model,
    save_json_model,
)

STAGE_STATUS_FILENAME = "stage_status.json"
PIPELINE_STAGE_ORDER: tuple[StageName, ...] = ("script", "tts", "subtitles", "video")

# Mapeo canónico `channel_mode` -> etiqueta corta usada en nombres de archivo de `prompts/`
_MODE_PROMPT_TAGS: dict[str, str] = {
    "archive_documentary": "archive",
    "sleep_history": "sleep",
    "relatos_nocturnos": "relatos_nocturnos",
    "confesiones_venganza": "confesiones_venganza",
}
_ALL_MODE_PROMPT_TAGS: tuple[str, ...] = (
    "archive",
    "sleep",
    "relatos_nocturnos",
    "confesiones_venganza",
)
_KNOWN_PROMPT_LANG_DIRS: frozenset[str] = frozenset({"es", "en", "pt", "fr", "de", "it"})


@dataclass(frozen=True, slots=True)
class StageHashDiff:
    """Diferencia detallada entre el hash guardado y el hash actual de una etapa."""

    stage: StageName
    stored_hash: str
    current_hash: str
    changed: tuple[tuple[str, str, str], ...]
    added: tuple[tuple[str, str], ...]
    removed: tuple[tuple[str, str], ...]
    legacy_without_components: bool = False

    @property
    def is_different(self) -> bool:
        return self.stored_hash != self.current_hash


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(payload: Any) -> str:
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return _sha256_bytes(serialized.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return _sha256_bytes(f"missing:{path.name}".encode("utf-8"))
    h = hashlib.sha256()
    h.update(f"file:{path.name}:{path.stat().st_size}\n".encode("utf-8"))
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _extract_script_job_config_payload(run_dir: Path) -> dict[str, Any] | None:
    """Extrae únicamente los campos de `00_job_config.json` que afectan a la etapa `script`.

    Excluye deliberadamente `created_at`, `pause_after_script`, `tts_provider`, `overrides`
    y las secciones no-script (`tts`, `audio`, `visual`, `packaging`) de `resolved_channel_config`.
    """
    cfg_path = run_dir / "00_job_config.json"
    if not cfg_path.is_file():
        return None
    try:
        job_cfg = load_json_model(JobRunConfig, cfg_path)
    except (ValidationError, ValueError, OSError):
        return None
    return {
        "source_mode": job_cfg.source_mode,
        "custom_topic": job_cfg.custom_topic,
        "custom_tone": job_cfg.custom_tone,
        "target_duration_minutes": job_cfg.target_duration_minutes,
        "target_words": job_cfg.target_words,
        "pinned_reddit_post_id": job_cfg.pinned_reddit_post_id,
        "pinned_reddit_post": job_cfg.pinned_reddit_post,
        "test_mode": bool(job_cfg.test_mode),
    }


def _collect_script_prompt_files(
    prompts_dir: str | Path,
    *,
    channel_mode: str,
    language: str,
) -> list[tuple[str, Path]]:
    """Devuelve `(rel_posix_path, abs_path)` ordenados de los prompts aplicables a `script`.

    Filtra estrictamente:
    - Solo prompts de la etapa `script` (`01*`, `oral_*`, `original_*`, `scene_*`), excluyendo `04_*` / packaging.
    - Solo el idioma del canal (excluye subdirectorios de otros idiomas, ej. `prompts/es/` para canales `en`).
    - Solo el modo del canal y prompts compartidos sin etiqueta de otro modo (corrige el bug de
      `archive_documentary` vs `archive` y `sleep_history` vs `sleep`).
    """
    p_root = Path(prompts_dir)
    if not p_root.is_dir():
        return []

    mode_norm = str(channel_mode or "").strip().lower()
    active_tag = _MODE_PROMPT_TAGS.get(mode_norm, mode_norm)
    other_tags = tuple(tag for tag in _ALL_MODE_PROMPT_TAGS if tag != active_tag)
    lang_base = str(language or "en").strip().lower().split("-")[0]

    candidates: list[tuple[str, Path]] = []
    for p_file in p_root.rglob("*.md"):
        if not p_file.is_file():
            continue
        rel_posix = p_file.relative_to(p_root).as_posix()
        rel_parts = rel_posix.split("/")
        # Si vive bajo un subdirectorio de idioma (ej. `es/...`), incluir solo si coincide con el idioma del canal
        if len(rel_parts) > 1 and rel_parts[0].lower() in _KNOWN_PROMPT_LANG_DIRS:
            if rel_parts[0].lower() != lang_base:
                continue
        name_l = p_file.name.lower()
        if not name_l.startswith(("01", "oral_", "original_", "scene_")):
            continue
        if active_tag and active_tag in name_l:
            candidates.append((rel_posix, p_file))
        elif not any(other in name_l for other in other_tags):
            candidates.append((rel_posix, p_file))

    candidates.sort(key=lambda item: item[0])
    return candidates


# Campos agregados después de que existieran jobs: en su valor por defecto no cambian el audio ni el hash,
# así un job ya narrado no se vuelve a masterizar solo porque creció el esquema.
_TTS_FIELDS_HASHED_ONLY_IF_SET = (
    "emphasis_pause_ms_range",
    "update_pause_ms_range",
    "chunk_words_range",
    "dialogue_speed_factor",
    "kokoro",
    "punchline_pause_ms_range",
    "voices_by_gender",
    "emotion_prosody",
    "age_prosody",
)
_AUDIO_FIELDS_HASHED_ONLY_IF_SET = ("enable_card_sfx",)


def _tts_config_payload(tts: TTSConfig) -> dict[str, Any]:
    payload = tts.model_dump(mode="json")
    for name in _TTS_FIELDS_HASHED_ONLY_IF_SET:
        if getattr(tts, name) == TTSConfig.model_fields[name].get_default(call_default_factory=True):
            payload.pop(name)
    return payload


def _audio_config_payload(audio: AudioConfig) -> dict[str, Any]:
    payload = audio.model_dump(mode="json")
    for name in _AUDIO_FIELDS_HASHED_ONLY_IF_SET:
        if getattr(audio, name) == AudioConfig.model_fields[name].default:
            payload.pop(name)
    return payload


def compute_stage_input_components(
    stage: StageName,
    run_dir: str | Path,
    channel_cfg: ChannelConfig,
    *,
    test_mode: bool = False,
    smoke: bool = False,
    prompts_dir: str | Path = "prompts",
    channels_dir: str | Path = "channels",  # mantenido por compatibilidad de firma; no se hashea el YAML crudo
) -> dict[str, str]:
    """Calcula el mapa determinista `{component_key: sha256_hex}` acotado al alcance de `stage`.

    Alcance estricto:
    - `script`: metadatos (`channel_id`, `channel_mode`, `language`, `niche`, `test_mode`, `smoke`),
      `source`, `script`, `llm`, campos de guion de `00_job_config.json` y templates de prompt
      aplicables al modo/idioma. NO incluye `tts`, `audio`, `visual`, `packaging` ni el YAML crudo.
    - `tts`: metadatos + `tts` + `audio` + `02_script.json`.
    - `subtitles`: metadatos + configuración de subtítulos + `02_script.json` + `03_voice_clean.wav`.
    - `video`: metadatos + `visual` + `02_script.json` + `03_audio_manifest.json` + `03_master.wav`
      (+ `04_subtitles.ass` si corresponde quemar subtítulos).
    """
    _ = channels_dir  # deliberadamente ignorado para no invalidar `script` por cambios ajenos en el YAML
    root = Path(run_dir)
    components: dict[str, str] = {}

    meta_payload: dict[str, Any] = {
        "stage": stage,
        "channel_id": channel_cfg.channel_id,
        "channel_mode": channel_cfg.channel_mode,
        "language": channel_cfg.language,
        "test_mode": bool(test_mode),
        "smoke": bool(smoke),
    }
    if stage == "script":
        meta_payload["niche"] = channel_cfg.niche
    components["meta"] = _sha256_json(meta_payload)

    if stage == "script":
        components["config.source"] = _sha256_json(channel_cfg.source.model_dump(mode="json"))
        components["config.script"] = _sha256_json(channel_cfg.script.model_dump(mode="json"))
        components["config.llm"] = _sha256_json(channel_cfg.llm.model_dump(mode="json"))
        job_script_cfg = _extract_script_job_config_payload(root)
        if job_script_cfg is not None:
            components["job_config.script"] = _sha256_json(job_script_cfg)
        for rel_posix, p_file in _collect_script_prompt_files(
            prompts_dir,
            channel_mode=channel_cfg.channel_mode,
            language=channel_cfg.language,
        ):
            components[f"prompt:{rel_posix}"] = _sha256_file(p_file)
    elif stage == "tts":
        components["config.tts"] = _sha256_json(_tts_config_payload(channel_cfg.tts))
        components["config.audio"] = _sha256_json(_audio_config_payload(channel_cfg.audio))
        components["file:02_script.json"] = _sha256_file(root / "02_script.json")
    elif stage == "subtitles":
        components["config.subtitles"] = _sha256_json(
            {
                "subtitle_style": channel_cfg.visual.subtitle_style,
                "language": channel_cfg.language,
                "channel_mode": channel_cfg.channel_mode,
            }
        )
        components["file:02_script.json"] = _sha256_file(root / "02_script.json")
        components["file:03_voice_clean.wav"] = _sha256_file(root / "03_voice_clean.wav")
    elif stage == "video":
        components["config.visual"] = _sha256_json(channel_cfg.visual.model_dump(mode="json"))
        components["file:02_script.json"] = _sha256_file(root / "02_script.json")
        components["file:03_audio_manifest.json"] = _sha256_file(root / "03_audio_manifest.json")
        components["file:03_master.wav"] = _sha256_file(root / "03_master.wav")
        if channel_cfg.visual.should_burn_subtitles:
            components["file:04_subtitles.ass"] = _sha256_file(root / "04_subtitles.ass")

    return dict(sorted(components.items()))


def hash_input_components(components: dict[str, str]) -> str:
    """Combina de forma determinista un mapa `{component_key: sha256_hex}` en un único SHA-256."""
    h = hashlib.sha256()
    for key in sorted(components):
        h.update(f"{key}={components[key]}\n".encode("utf-8"))
    return h.hexdigest()


def compute_stage_input_hash(
    stage: StageName,
    run_dir: str | Path,
    channel_cfg: ChannelConfig,
    *,
    test_mode: bool = False,
    smoke: bool = False,
    prompts_dir: str | Path = "prompts",
    channels_dir: str | Path = "channels",
) -> str:
    """Calcula un SHA-256 determinista de los inputs efectivos acotados al alcance de `stage`."""
    components = compute_stage_input_components(
        stage,
        run_dir,
        channel_cfg,
        test_mode=test_mode,
        smoke=smoke,
        prompts_dir=prompts_dir,
        channels_dir=channels_dir,
    )
    return hash_input_components(components)


def diff_stage_input_components(
    stage: StageName,
    *,
    stored_hash: str,
    stored_components: dict[str, str] | None,
    current_hash: str,
    current_components: dict[str, str],
) -> StageHashDiff:
    """Compara los componentes guardados vs los actuales y devuelve un diff estructurado."""
    prev = dict(stored_components or {})
    if not prev:
        return StageHashDiff(
            stage=stage,
            stored_hash=stored_hash,
            current_hash=current_hash,
            changed=(),
            added=(),
            removed=(),
            legacy_without_components=stored_hash != current_hash,
        )

    changed: list[tuple[str, str, str]] = []
    added: list[tuple[str, str]] = []
    removed: list[tuple[str, str]] = []

    all_keys = sorted(set(prev) | set(current_components))
    for key in all_keys:
        if key not in prev:
            added.append((key, current_components[key]))
        elif key not in current_components:
            removed.append((key, prev[key]))
        elif prev[key] != current_components[key]:
            changed.append((key, prev[key], current_components[key]))

    return StageHashDiff(
        stage=stage,
        stored_hash=stored_hash,
        current_hash=current_hash,
        changed=tuple(changed),
        added=tuple(added),
        removed=tuple(removed),
        legacy_without_components=False,
    )


def format_stale_checkpoint_message(
    diff: StageHashDiff,
    *,
    next_stage: str = "audio",
    max_items: int = 12,
) -> str:
    """Construye un mensaje de error/warning legible con diff explícito de claves/archivos y hashes."""
    lines = [
        f"El checkpoint de `{diff.stage}` en `stage_status.json` está desactualizado "
        f"(hash guardado={diff.stored_hash[:12]} [{diff.stored_hash}] vs "
        f"hash actual={diff.current_hash[:12]} [{diff.current_hash}]).",
    ]
    if diff.legacy_without_components:
        lines.append(
            "Detalle: el checkpoint guardado usa el formato legado (sin desglose `input_components` por clave/archivo)."
        )
    else:
        entries: list[str] = []
        for key, old_h, new_h in diff.changed:
            entries.append(f"  - MODIFICADO {key}: guardado={old_h[:12]} -> actual={new_h[:12]}")
        for key, new_h in diff.added:
            entries.append(f"  - AGREGADO   {key}: actual={new_h[:12]}")
        for key, old_h in diff.removed:
            entries.append(f"  - ELIMINADO  {key}: guardado={old_h[:12]}")
        if entries:
            lines.append("Cambios detectados:")
            lines.extend(entries[:max_items])
            if len(entries) > max_items:
                lines.append(f"  ... y {len(entries) - max_items} cambio(s) adicional(es).")
        else:
            lines.append(
                "Detalle: todos los componentes coinciden individualmente pero cambió la fórmula del hash global."
            )
    lines.append(
        f"Re-ejecutá la etapa `{diff.stage}` antes de pasar a `{next_stage}`, "
        f"o pasá `--ignore-stale-checkpoint` si el cambio fue intencional."
    )
    return "\n".join(lines)


def load_stage_status(run_dir: str | Path) -> StageStatusDocument | None:
    """Carga `stage_status.json` si existe y es válido; devuelve `None` en caso contrario."""
    path = Path(run_dir) / STAGE_STATUS_FILENAME
    if not path.is_file():
        return None
    try:
        return load_json_model(StageStatusDocument, path)
    except (ValidationError, ValueError, OSError):
        return None


def record_stage_status(
    run_dir: str | Path,
    *,
    job_id: str,
    channel_id: str,
    stage: StageName,
    status: StageCheckpointStatus,
    input_hash: str,
    input_components: dict[str, str] | None = None,
    output_files: list[str] | None = None,
    error: str | None = None,
) -> StageStatusDocument:
    """Actualiza atómicamente `runs/{job_id}/stage_status.json` para la etapa indicada."""
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing = load_stage_status(root)
    stages = dict(existing.stages) if existing is not None else {}

    now_iso = _utc_now_iso()
    cleaned_outputs = [str(f).strip() for f in (output_files or []) if str(f).strip()]
    cleaned_components = {
        str(k).strip(): str(v).strip()
        for k, v in (input_components or {}).items()
        if str(k).strip() and str(v).strip()
    }
    stages[stage] = StageCheckpointEntry(
        stage=stage,
        status=status,
        input_hash=input_hash,
        input_components=cleaned_components,
        output_files=cleaned_outputs,
        updated_at=now_iso,
        error=error,
    )
    doc = StageStatusDocument(
        job_id=job_id,
        channel_id=channel_id,
        stages=stages,
        updated_at=now_iso,
    )
    save_json_model(doc, root / STAGE_STATUS_FILENAME)
    return doc


def is_stage_checkpoint_valid(
    run_dir: str | Path,
    stage: StageName,
    expected_input_hash: str,
) -> bool:
    """Devuelve True si `stage` está `completed` (sin error) en `stage_status.json`, el hash coincide y existen sus outputs."""
    root = Path(run_dir)
    doc = load_stage_status(root)
    if doc is None:
        return False
    entry = doc.stages.get(stage)
    if entry is None or entry.status != "completed" or entry.error:
        return False
    if entry.input_hash != expected_input_hash:
        return False
    if not entry.output_files:
        return False
    for rel in entry.output_files:
        target = root / rel
        if not target.is_file() or target.stat().st_size == 0:
            return False
    return True


def stages_from_resume_point(resume_from: StageName | None) -> tuple[StageName, ...]:
    """Devuelve la sub-tupla de etapas a ejecutar desde `resume_from` (inclusive)."""
    if resume_from is None:
        return PIPELINE_STAGE_ORDER
    idx = PIPELINE_STAGE_ORDER.index(resume_from)
    return PIPELINE_STAGE_ORDER[idx:]
