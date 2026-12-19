# CONTRACTS.md — Contratos de datos de `yt-story-lab`

> **Nota:** Este documento es la fuente de verdad de los esquemas de entrada/salida entre etapas del pipeline. Cualquier cambio en `src/models.py` debe reflejarse aquí en el mismo cambio (ver `AGENTS.md`).

## Convenciones generales

- Todos los modelos Pydantic v2 heredan de `StrictModel` con `extra="forbid"` (se rechaza cualquier campo no declarado).
- Codificación obligatoria: **UTF-8** tanto para JSON como para YAML.
- Las cadenas marcadas como **no vacías** no pueden ser `""` ni contener solo espacios en blanco.
- Las fechas/horas usan formato **ISO-8601** (preferentemente UTC).
- Los artefactos de una ejecución viven en `runs/{job_id}/`.
- Las configuraciones de canal viven en `channels/{channel_id}.yaml`.

## Helpers de persistencia JSON (`src/models.py`)

- `save_json_model(model: BaseModel, path: str | Path) -> Path`: crea directorios padre si no existen y guarda `model.model_dump_json(indent=2) + "\n"` en UTF-8 de forma **atómica** (archivo temporal en el mismo directorio + `fsync` + `os.replace`).
- `load_json_model(model_cls: type[T], path: str | Path) -> T`: lee el archivo en UTF-8 y valida con `model_cls.model_validate_json(...)` (lanza `pydantic.ValidationError` ante JSON inválido o violaciones de contrato).

---

## 0. `00_job_config.json` — `JobRunConfig`

Configuración efectiva y overrides por corrida para un job (opcional; si no existe, el pipeline carga `channels/{channel_id}.yaml`).

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `job_id` | `string` | Sí | No vacía. |
| `base_channel` | `string` | Sí | No vacía (ID/slug del canal base). |
| `resolved_channel_config` | `ChannelConfig` | Sí | Instancia completa y validada del canal con los overrides ya aplicados. |
| `overrides` | `object (dict)` | No (`{}`) | Registro explícito de campos sobrescritos respecto al canal base. |
| `source_mode` | `"channel_default" \| "original" \| "reddit"` | No (`"channel_default"`) | Literal exacto. |
| `custom_topic` | `string \| null` | No (`null`) | Si está presente, no vacía; premisa/temática obligatoria para la etapa 01. |
| `custom_tone` | `string \| null` | No (`null`) | Si está presente, no vacía; tono/estilo narrativo para la etapa 01. |
| `target_duration_minutes` | `float \| null` | No (`null`) | Si está presente, `> 0`. |
| `target_words` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. |
| `pinned_reddit_post_id` | `string \| null` | No (`null`) | Si está presente, no vacía (ID de post Reddit fijado). |
| `pinned_reddit_post` | `object \| null` | No (`null`) | Snapshot del post fijado (`id`, `subreddit`, `title`, `selftext`, `score`, `url`, `word_count`); si está presente, `title` y `selftext` deben ser no vacíos. |
| `test_mode` | `bool` | No (`false`) | Booleano. |
| `pause_after_script` | `bool` | No (`false`) | Si es `true`, `cli run` pausa al completar `02_script.json` marcando `paused_after_script` en SQLite. |
| `created_at` | `string (ISO-8601 UTC)` | No (UTC actual) | Cadena no vacía validada con `datetime.fromisoformat`. |

```json
{
  "job_id": "20261218_001",
  "base_channel": "demo_en",
  "resolved_channel_config": { "...": "ChannelConfig completo" },
  "overrides": {
    "tts.voice": "af_heart"
  },
  "source_mode": "original",
  "custom_topic": "A subway train that stops at a forgotten station from 1924",
  "custom_tone": "melancholic noir suspense",
  "target_duration_minutes": 12.0,
  "target_words": 1800,
  "pinned_reddit_post_id": null,
  "pinned_reddit_post": null,
  "test_mode": false,
  "pause_after_script": true,
  "created_at": "2026-12-18T22:00:00+00:00"
}
```

---

## 1. `01_source.json` — `SourceDocument`

Origen de la historia capturada para un job.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `source_type` | `"reddit" \| "original"` | Sí | Literal exacto. |
| `source_id` | `string` | Sí | No vacía. |
| `url` | `string \| null` | No (`null`) | Si está presente, no vacía. Obligatoria cuando `source_type == "reddit"`. |
| `title` | `string` | Sí | No vacía. |
| `raw_text` | `string` | Sí | No vacía. |
| `subreddit` | `string \| null` | No (`null`) | Si está presente, no vacía. Obligatoria cuando `source_type == "reddit"`. |
| `score` | `integer \| null` | No (`null`) | Entero (puede ser `null` en historias originales). |
| `fetched_at` | `string (datetime ISO-8601)` | Sí | Fecha/hora de obtención. |

```json
{
  "source_type": "reddit",
  "source_id": "t3_abc123",
  "url": "https://www.reddit.com/r/shortstories/comments/abc123/example/",
  "title": "The Last Lighthouse Keeper",
  "raw_text": "Every winter the fog swallowed the headland...",
  "subreddit": "shortstories",
  "score": 1420,
  "fetched_at": "2026-12-18T12:00:00Z"
}
```

---

## 2. `02_script.json` — `ScriptDocument`

Guion estructurado y narrable.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `job_id` | `string` | Sí | No vacía. |
| `channel_id` | `string` | Sí | No vacía. |
| `title` | `string` | Sí | No vacía. |
| `language` | `string` | Sí | No vacía, longitud entre 2 y 10 (ej. `"en"`, `"es"`, `"es-AR"`). |
| `target_duration_sec` | `integer` | Sí | `> 0`. |
| `scenes` | `list[Scene]` | Sí | `min_length = 1`. |

### `Scene`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `scene_id` | `integer` | Sí | `>= 1`. |
| `chapter_title` | `string \| null` | No (`null`) | Si está presente, no vacía. |
| `narration_text` | `string` | Sí | No vacía. |
| `visual_prompt` | `string` | Sí | No vacía. |
| `mood` | `string` | Sí | No vacía. |
| `pause_after_ms` | `integer` | No (`600`) | `>= 0`. |

**Invariantes:**
- `scenes` no puede estar vacía.
- Los `scene_id` deben ser únicos, estrictamente crecientes y secuenciales comenzando en `1` (`1, 2, ..., N`).

```json
{
  "job_id": "20261218_001",
  "channel_id": "demo_en",
  "title": "The Last Lighthouse Keeper",
  "language": "en",
  "target_duration_sec": 40,
  "scenes": [
    {
      "scene_id": 1,
      "chapter_title": "Arrival",
      "narration_text": "Every winter the fog swallowed the headland.",
      "visual_prompt": "Moody stone lighthouse at dusk surrounded by dense ocean fog, cinematic lighting",
      "mood": "mysterious",
      "pause_after_ms": 600
    }
  ]
}
```

---

## 3. `03_audio_manifest.json` — `AudioManifest`

Metadatos del audio generado y sincronización por escena.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `voice_clean_path` | `string` | Sí | No vacía. |
| `master_audio_path` | `string` | Sí | No vacía. |
| `duration_sec` | `float` | Sí | `> 0`. |
| `lufs_measured` | `float` | Sí | `<= 0.0`. |
| `scene_timings` | `list[SceneTiming]` | Sí | `min_length = 1`. |

### `SceneTiming`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `scene_id` | `integer` | Sí | `>= 1`. |
| `start_ms` | `integer` | Sí | `>= 0`. |
| `end_ms` | `integer` | Sí | `> start_ms`. |

**Invariantes:**
- Los `scene_id` en `scene_timings` deben ser únicos y estrictamente crecientes.
- Los intervalos no pueden solaparse: `scene_timings[i].start_ms >= scene_timings[i - 1].end_ms`.

```json
{
  "voice_clean_path": "runs/20261218_001/voice_clean.wav",
  "master_audio_path": "runs/20261218_001/master_audio.wav",
  "duration_sec": 38.4,
  "lufs_measured": -16.1,
  "scene_timings": [
    { "scene_id": 1, "start_ms": 0, "end_ms": 19200 },
    { "scene_id": 2, "start_ms": 19200, "end_ms": 38400 }
  ]
}
```

---

## 4. `04_timestamps.json` — `TimestampsDocument`

Palabras alineadas temporalmente para subtítulos y sincronización fina.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `language` | `string` | Sí | No vacía, longitud entre 2 y 10. |
| `words` | `list[WordTimestamp]` | Sí | `min_length = 1`. |

### `WordTimestamp`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `word` | `string` | Sí | No vacía. |
| `start_ms` | `integer` | Sí | `>= 0`. |
| `end_ms` | `integer` | Sí | `>= start_ms`. |
| `probability` | `float` | Sí | `0.0 <= probability <= 1.0`. |

**Invariantes:**
- Los `start_ms` deben ser monótonos no decrecientes (`words[i].start_ms >= words[i - 1].start_ms`).

```json
{
  "language": "en",
  "words": [
    { "word": "Every", "start_ms": 100, "end_ms": 340, "probability": 0.98 },
    { "word": "winter", "start_ms": 350, "end_ms": 680, "probability": 0.96 }
  ]
}
```

---

## 5. `05_video_manifest.json` — `VideoManifest`

Detalles técnicos del render final de video.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `output_path` | `string` | Sí | No vacía. |
| `resolution` | `string` | Sí | Patrón `^\d{3,5}x\d{3,5}$` (ej. `"1920x1080"`). |
| `fps` | `integer` | Sí | `1 <= fps <= 120`. |
| `duration_sec` | `float` | Sí | `> 0`. |
| `encoder_used` | `string` | Sí | No vacía (ej. `"libx264"`, `"h264_nvenc"`). |
| `visual_mode` | `"scenes" \| "atmosphere"` | Sí | Literal exacto. |

```json
{
  "output_path": "runs/20261218_001/final.mp4",
  "resolution": "1920x1080",
  "fps": 30,
  "duration_sec": 38.4,
  "encoder_used": "libx264",
  "visual_mode": "scenes"
}
```

---

## 6. `06_metadata.json` — `MetadataDocument`

Empaquetado final para publicación en YouTube.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `title_options` | `list[string]` | Sí | Longitud exacta de **5** elementos; cada string no vacía. |
| `selected_title_index` | `integer` | Sí | `0 <= selected_title_index <= 4`. |
| `description` | `string` | Sí | No vacía. |
| `chapters` | `list[Chapter]` | No (`[]`) | Si no está vacía: primer capítulo con `start_sec == 0` y `start_sec` estrictamente creciente. |
| `tags` | `list[string]` | No (`[]`) | Cada elemento no vacío. |
| `thumbnail_hook` | `string \| null` | No (`null`) | Texto ultra corto de 2 a 4 palabras para la miniatura seleccionada (sincronizado con `thumbnail_variants[selected_thumbnail_index].hook_text`); si está presente, no vacía. |
| `thumbnail_hooks` | `list[string]` | No (`[]`) | Lista de hasta 3 hooks psicológicamente distintos de 2 a 4 palabras para las variantes de miniatura; cada elemento no vacío. |
| `thumbnail_path` | `string` | Sí | No vacía. |
| `thumbnail_params` | `ThumbnailParams \| null` | No (`null`) | Parámetros opcionales guardados por Thumbnail Studio (`template_id`, `subtitle_badge`, `accent_color`, `background_path`). |
| `thumbnail_variants` | `list[ThumbnailVariantMeta]` | No (`[]`) | Variantes de miniatura generadas automáticamente en Etapa 04 (`thumb_variants/variant_1..3.png`). |
| `selected_thumbnail_index` | `integer` | No (`0`) | Índice `>= 0` de la variante activa; si `thumbnail_variants` no está vacía, debe ser `< len(thumbnail_variants)`. |
| `youtube_video_id` | `string \| null` | No (`null`) | Si está presente, no vacía. |

### `ThumbnailVariantMeta`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `index` | `integer` | Sí | `>= 0` (posición de la variante: `0`, `1`, `2`). |
| `label` | `string` | Sí | No vacía (etiqueta corta del ángulo o variante). |
| `path` | `string` | Sí | No vacía (ruta relativa al job, ej. `"thumb_variants/variant_1.png"`). |
| `hook_text` | `string` | Sí | No vacía (hook de 2 a 4 palabras renderizado en la variante). |
| `template_id` | `string` | Sí | No vacía (ID de plantilla en `templates/thumbnails/`). |
| `accent_color` | `string` | Sí | Color hexadecimal `^#[0-9A-Fa-f]{6}$`. |
| `background_path` | `string \| null` | No (`null`) | Si está presente, no vacía (ruta relativa del fondo usado). |

### `ThumbnailParams`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `template_id` | `string` | Sí | No vacía (ID o nombre de plantilla en `templates/thumbnails/`). |
| `subtitle_badge` | `string` | No (`""`) | Texto del badge secundario (puede ser vacío). |
| `accent_color` | `string` | Sí | Color hexadecimal `^#[0-9A-Fa-f]{6}$`. |
| `background_path` | `string` | Sí | Ruta relativa o de asset del fondo seleccionado (no vacía). |

### `Chapter`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `start_sec` | `integer` | Sí | `>= 0`. |
| `title` | `string` | Sí | No vacía. |

```json
{
  "title_options": [
    "The Last Lighthouse Keeper",
    "Alone in the Fog: A Lighthouse Story",
    "What the Keeper Saw in the Storm",
    "The Signal That Never Stopped",
    "Winter at the Edge of the Sea"
  ],
  "selected_title_index": 0,
  "description": "A quiet story set on a foggy coastline.",
  "chapters": [
    { "start_sec": 0, "title": "Arrival" }
  ],
  "tags": ["storytelling", "mystery", "sleep story"],
  "thumbnail_hook": "IT NEVER STOPPED",
  "thumbnail_path": "runs/20261218_001/thumbnail.png",
  "youtube_video_id": null
}
```

---

## 7. Configuración de canal (`channels/{channel_id}.yaml`) — `ChannelConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `channel_id` | `string` | Sí | Patrón `^[a-z0-9][a-z0-9_-]*$`. |
| `name` | `string` | Sí | No vacía. |
| `language` | `string` | Sí | No vacía, longitud entre 2 y 10. |
| `niche` | `string` | Sí | No vacía. |
| `source` | `SourceConfig` | Sí | Ver abajo. |
| `script` | `ScriptConfig` | No (`ScriptConfig()`) | Ver abajo. |
| `llm` | `LLMConfig` | Sí | Ver abajo. |
| `tts` | `TTSConfig` | Sí | Ver abajo. |
| `audio` | `AudioConfig` | Sí | Ver abajo. |
| `visual` | `VisualConfig` | Sí | Ver abajo. |
| `packaging` | `PackagingConfig` | Sí | Ver abajo. |

### `SourceConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `type` | `"reddit" \| "original"` | Sí | Literal exacto. |
| `subreddits` | `list[string]` | No (`[]`) | Cada string no vacía. Obligatoria y no vacía cuando `type == "reddit"`. |
| `min_score` | `integer` | No (`0`) | `>= 0`. |
| `min_words` | `integer` | No (`0`) | `>= 0`. |
| `max_age_days` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. |

### `ScriptConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `target_duration_sec` | `integer \| null` | No (`null`) | Si está presente, `> 0`. |
| `min_words` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. |
| `max_words` | `integer \| null` | No (`null`) | Si está presente, `>= 1` y `>= min_words` cuando ambos se definen. |
| `min_scenes` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. |
| `max_scenes` | `integer \| null` | No (`null`) | Si está presente, `>= 1` y `>= min_scenes` cuando ambos se definen. |

### `LLMConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `provider` | `string` | Sí | No vacía. |
| `model` | `string \| null` | No (`null`) | Si está presente, no vacía. Si es `null`, delega en `LLM_DEFAULT_MODEL` de `.env`. |
| `temperature` | `float` | No (`0.7`) | `0.0 <= temperature <= 2.0`. |
| `max_tokens` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. Límite base de tokens de salida para el proveedor LLM. |

### `TTSConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `provider` | `"edge" \| "kokoro" \| "elevenlabs" \| "openai"` | Sí | Literal exacto. |
| `voice` | `string` | Sí | No vacía. |
| `speed` | `float` | No (`1.0`) | `0.25 < speed <= 4.0`. |

### `AudioConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `ambient_track` | `string \| null` | No (`null`) | Si está presente, no vacía. |
| `ambient_db` | `float` | No (`-24.0`) | `<= 0.0`. |
| `target_lufs` | `float` | No (`-16.0`) | `-36.0 <= target_lufs <= 0.0`. |

### `VisualConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `mode` | `"scenes" \| "atmosphere"` | Sí | Literal exacto. |
| `resolution` | `string` | Sí | Patrón `^\d{3,5}x\d{3,5}$`. |
| `fps` | `integer` | No (`30`) | `1 <= fps <= 120`. |
| `enable_subtitles` | `bool` | No (`true`) | Booleano. |
| `subtitle_style` | `string \| null` | No (`null`) | Si está presente, no vacía. |
| `image_provider` | `string \| null` | No (`null`) | Si está presente, no vacía. Obligatoria cuando `mode == "scenes"`. |
| `loop_asset` | `string \| null` | No (`null`) | Si está presente, no vacía. Archivo opcional dentro de `assets/loops/` (ej. `"assets/loops/rain.mp4"` o `"rain.mp4"`) usado en modo `atmosphere`; `null` selecciona automáticamente/aleatoriamente entre los loops disponibles. |

### `PackagingConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `thumbnail_template` | `string` | Sí | No vacía. |
| `brand_colors` | `list[string]` | Sí | `min_length = 1`; cada color con patrón hexadecimal `^#[0-9A-Fa-f]{6}$`. |
| `default_tags` | `list[string]` | No (`[]`) | Cada string no vacía. |
