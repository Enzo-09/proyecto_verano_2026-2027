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
| `tts_provider` | `"edge" \| "kokoro" \| "elevenlabs" \| "openai" \| null` | No (`null`) | Selector opcional de proveedor TTS a nivel de job; si está presente, sincroniza `resolved_channel_config.tts.provider`. |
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

## 2a-00. `02a_fact_pack.json` — `FactPack`

Paquete de grounding externo verificado obtenido desde Wikipedia (MediaWiki API en inglés) antes del `HistoricalCard` y el `outline` únicamente en modos documentales/históricos (`archive_documentary`). Actúa como lista cerrada de entidades, hitos, hechos comprobables y citas verificadas para evitar alucinaciones. Si el job no tiene `custom_topic`, la búsqueda usa el nicho del canal y puede traer el artículo de otro caso: cuando no menciona al sujeto del blueprint, la etapa 01 lo ignora y borra el archivo del run.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `topic` | `string` | Sí | No vacía; tema del job usado para la consulta. |
| `source_title` | `string \| null` | No (`null`) | Si está presente, no vacía; título del artículo verificado en Wikipedia. |
| `source_url` | `string \| null` | No (`null`) | Si está presente, no vacía; URL canónica del artículo consultado. |
| `verified_summary` | `string` | Sí | No vacía; resumen limpio del artículo verificado. |
| `verified_timeline` | `list[FactSheetDate]` | No (`[]`) | Fechas y eventos reales extraídos del texto (`date`, `event`). |
| `verified_entities` | `list[string]` | No (`[]`) | Lista cerrada de personas, lugares e instituciones reales mencionadas en la fuente; cada elemento no vacío. |
| `key_facts` | `list[string]` | No (`[]`) | Lista de hechos concretos comprobables (números, dimensiones, hallazgos, teorías reales); cada elemento no vacío. |
| `verified_quotes` | `list[string]` | No (`[]`) | Citas textuales directas existentes en la fuente; cada elemento no vacío. |
| `fetched_at` | `string (datetime ISO-8601 UTC)` | No (UTC actual) | Fecha/hora de obtención. |

---

## 2a-0. `02a_historical_card.json` — `HistoricalCard` (y `02a_fact_sheet.json` — `FactSheet`)

Ficha histórica de fact-check, coherencia de época y `fact_sheet` estructurado generada antes del blueprint (`prompts/01_fact_sheet_archive.md` para `archive_documentary`, `prompts/01_fact_check_sleep.md` para `sleep_history`, o `prompts/01_fact_check.md` como fallback). En `archive_documentary`, además se persiste `02a_fact_sheet.json` (`FactSheet`) como fuente de verdad previa al guion. También se utiliza para la etiqueta de fecha exacta en la miniatura (`06_metadata.json`).

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `exact_period` | `string` | Sí | No vacía; año o siglo exacto sin rangos amplios (ej. `"1845"`, `"48 BC"`, `"3rd Century BC"`). |
| `thumbnail_date_label` | `string` | Sí | No vacía; etiqueta corta de fecha/época para el eyebrow de la miniatura (ej. `"1845"`, `"48 BC"`, `"1977"`). |
| `specific_location` | `string` | Sí | No vacía; lugar concreto y verificable (ej. `"Alexandria, Ptolemaic Egypt"`). |
| `verifiable_facts` | `list[string]` | Sí | `min_length = 1` (5 a 8 hechos verificables recomendados); cada elemento no vacío. |
| `period_material_vocabulary` | `list[string]` | Sí | `min_length = 1`; objetos, materiales, iluminación y vestimenta fieles a la época (ej. papiro, lámparas de aceite). |
| `anachronisms_to_avoid` | `list[string]` | No (`[]`) | Lista de objetos/términos anacrónicos prohibidos para esa época y lugar. |
| `real_entities` | `list[FactSheetEntity]` | No (`[]`) | Nombres reales de personas, barcos, lugares, instituciones o eventos verificados (`name`, `type`, `verified_role_or_detail`). |
| `key_dates` | `list[FactSheetDate]` | No (`[]`) | Fechas reales verificadas con su evento (`date`, `event`); sanitiza fechas placeholder `YYYY-01-01` -> `YYYY` y `YYYY-MM` -> `MONTH YYYY`. |
| `verified_quotes` | `list[string]` | No (`[]`) | Citas textuales verificadas y atribuibles; cada elemento no vacío. |
| `legend_or_unconfirmed` | `list[string]` | No (`[]`) | Partes que son leyenda, relato no confirmado o hipótesis disputada frente a hecho documentado; cada elemento no vacío. |
| `canonical_subject` | `string \| null` | No (`null`) | Nombre canónico y exacto del caso/episodio (ej. `"The Lead Masks Case"`). |
| `real_year` | `string \| null` | No (`null`) | Año o mes/año real del caso (sanitizado sin `YYYY-01-01`, ej. `"AUGUST 1966"` o `"1966"`). |
| `real_location` | `string \| null` | No (`null`) | Ubicación geográfica real y específica del caso (ej. `"Morro do Vintém, Niterói, Rio de Janeiro, Brazil"`). |
| `setting_type` | `string \| null` | No (`null`) | Tipo de escenario físico del caso (`coastal_hill`, `urban_archive`, `maritime`, `forest`, `mountain_snow`, `desert`, `interior_archive`, `aerial`, `volcanic_climate`) usado para seleccionar clips/animaciones de fondo coherentes. |
| `key_people` | `list[string]` | No (`[]`) | Lista de nombres reales de personas involucradas en el caso. |
| `verified_timeline` | `list[FactSheetDate]` | No (`[]`) | 5 a 8 hitos cronológicos reales del caso (`date`, `event`), sin fechas placeholder `YYYY-01-01`. |
| `core_mysteries` | `list[string]` | No (`[]`) | Preguntas o anomalías centrales verificadas del caso. |
| `forbidden_tangents` | `list[string]` | No (`[]`) | Lista explícita de otros casos, países, siglos o barcos/artefactos ajenos prohibidos para evitar deriva del LLM. |

---

## 2a. `02a_blueprint.json` — `ScriptBlueprint`

Plano narrativo estructurado y ficha de hechos verificados generado en el Paso 1 de la Etapa 01 (`prompts/01a_outline_archive.md` / `prompts/01a_outline_sleep.md` / `prompts/01a_outline.md`).

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `working_topic` | `string` | Sí | No vacía. |
| `era_and_setting` | `string` | Sí | No vacía. |
| `environment` | `string \| null` | No (`null`) | Si está presente, no vacía; etiqueta temática de escenario (`coastal_hill`, `urban_archive`, `snow_mountains`, `volcanic_climate`, `cabin_woods`, `space_station`, `night_window`, `open_water`, `great_lakes_storm`, `renaissance_city`, `interior_apothecary`, `desert`, `forest`, `ancient_harbor`, `ancient_city`, `medieval_town`, `aviation_ocean`, `arctic_ice`) usada para filtrar fondos y siluetas. |
| `environment_lock` | `EnvironmentLock \| null` | No (`null`) | Bloqueo ambiental opcional (`time_of_day`: `"dusk" \| "night" \| "pre-dawn"`, `weather`, `sky_visible`: `bool`, `ambient_sound_profile`) usado en `sleep_history` para garantizar coherencia total de clima, iluminación, visibilidad del cielo y perfil sonoro. |
| `sleep_scene_bible` | `SleepSceneBible \| null` | No (`null`) | Contrato de estado fijo por episodio para `sleep_history` (persistido también en `02a_sleep_scene_bible.json` antes de redactar secciones). |
| `story_bible` | `StoryBible \| null` | No (`null`) | Single Source of Truth bloqueada por episodio para `archive_documentary` (persistida también en `02a_story_bible.json` antes de redactar escenas). |
| `confession_leads` | `ConfessionLeads \| null` | No (`null`) | Protagonista y antagonista fijados por el outline de `confesiones_venganza`: `protagonist_name`, `protagonist_gender` (`"F" \| "M"`), `antagonist_name` y `antagonist_gender` (`"F" \| "M"`), los cuatro obligatorios dentro del objeto. De acá los toma la `CastBible`. Los blueprints anteriores sin este campo siguen siendo válidos. |
| `cast_bible` | `CastBible \| null` | No (`null`) | Ficha compacta de continuidad estricta de elenco y roles por episodio para `confesiones_venganza` (persistida también en `02a_cast_bible.json` antes de redactar escenas). |
| `core_angle` | `string` | Sí | No vacía. |
| `tone_profile` | `"calm_sleep" \| "investigative_documentary"` | Sí | Literal exacto. |
| `fact_sheet` | `FactSheet` | Sí | `canonical_subject` (`string \| null`), `real_year` (`string \| null`), `real_location` (`string \| null`), `setting_type` (`string \| null`), `exact_location` (`string \| null`), `key_people` (`list[string]`), `entities` (`name`, `type`, `verified_role_or_detail`), `verified_timeline` (`list[FactSheetDate]`), `key_dates` (`date`, `event`), `confirmed_facts`, `core_mysteries` (`list[string]`), `forbidden_tangents` (`list[string]`), `verified_quotes` (`list[string]`), `disputed_or_unknown`. |
| `visual_anchors` | `list[string]` | Sí | `min_length = 1`; cada elemento no vacío. |
| `blocks` | `list[BlueprintBlock]` | Sí | `min_length = 1`; cada bloque tiene `block_index >= 1`, `title`, `target_words >= 50`, `purpose`, `beats` (`min_length = 1`), `exclusive_facts` (`list[string]`, opcional, filtra strings en blanco, hechos concretos exclusivos asignados solo a ese bloque), `do_not_reveal_yet` (opcional, filtra strings en blanco), `visual_mood` (`string \| null`, opcional, atmósfera visual sugerida para el bloque) e `is_flashback` (`bool`, opcional, `false` por defecto; permite saltos cronológicos hacia atrás explícitos). |

### `02a_story_bible.json` — `StoryBible`

Single Source of Truth bloqueada generada antes de redactar las escenas en `archive_documentary` (también embebida en `ScriptBlueprint.story_bible`), inyectada en cada escena junto al ítem actual de `scene_outline` y las últimas 2 oraciones de la escena anterior, y validada escena por escena en el QA final de la Etapa 01.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `canonical_subject` | `string` | Sí | No vacía; sujeto o caso canónico exacto (ej. `"Kaspar Hauser"`). |
| `canonical_location` | `string` | Sí | No vacía; ubicación geográfica canónica permitida (ej. `"Nuremberg / Ansbach, Bavaria, Germany"`). |
| `canonical_timeframe` | `string` | Sí | No vacía; rango o año temporal canónico (ej. `"1828-1833"`). |
| `verified_timeline` | `list[StoryBibleTimelineEntry]` | Sí | `min_length = 1` (4 a 6 hitos cronológicos recomendados); cada ítem tiene `date` (fecha ISO exacta, sanitizada sin `YYYY-01-01`) y `event` (1 frase corta). Todas las escenas y tarjetas visuales deben usar exclusivamente estas fechas para esos hitos. |
| `canonical_entities` | `list[string]` | Sí | `min_length = 1`; lista de personas, lugares e instituciones reales permitidos en el episodio. |
| `verified_facts` | `list[StoryBibleVerifiedFactGroup]` | No (`[]`) | Lista opcional de bloques de hechos verificados agrupados por evento/expedición (`event_or_expedition`, `date_range`, `people`, `places_and_ships`, `confirmed_facts`) para separar estrictamente tripulaciones, lugares y fechas entre eventos distintos. |
| `scene_outline` | `list[StoryBibleSceneOutlineItem]` | Sí | `min_length = 1`; plan explícito escena por escena con `scene_index >= 1`, `scene_title`, `narrative_focus`, `time_window` (`string \| null`, ventana temporal cerrada de la escena, ej. `"1898–1900"`, `"Nov 1915"`), `events_covered` (`list[string]`, filtra strings en blanco, hechos cubiertos en la escena), `do_not_cover_yet` (`list[string]`, filtra strings en blanco, hechos reservados para escenas posteriores), `primary_milestone_date` (`string \| null`), `primary_milestone` (`string \| null`), `is_flashback` (`bool`, opcional, `false` por defecto; autoriza saltos cronológicos hacia atrás intencionales), `allow_overview` (`bool`, opcional, `false` por defecto; permite que la Escena 1 funcione como gancho panorámico sin exigir que inicie en el primer punto cronológico), `parallel_era` / `is_parallel_thread` (`bool`, opcionales, `false` por defecto; autorizan capítulos paralelos por región dentro del mismo período macro-histórico sin marcar solapamiento ni retroceso bloqueante), `is_epilogue` (`bool`, opcional, `false` por defecto; marca la escena final de cierre/legado habilitando menciones breves de la fecha central del evento y años posteriores) y `open_end` (`bool`, opcional, `false` por defecto; marca la ventana temporal como abierta hacia adelante sin exigir reservar eventos para escenas futuras). |

### `SceneRegenerationOutput` y `ContemporarySceneRegenerationOutput` (modelos internos de reintento por escena)

- `SceneRegenerationOutput`: salida JSON estructurada usada por `prompts/01h_regenerate_scene_archive.md` y `prompts/01m_repair_scene_qa.md` al regenerar selectivamente una escena individual de `02_script.json` que falló el QA determinista contra `StoryBible` o `VISUAL_PAYLOAD_VALIDATION` (hasta 3 reintentos). Contiene `narration_text` (`string` no vacía) y opcionalmente `chapter_title` (`string | null`), `visual_prompt` (`string | null`), `evidence_bullets` (`list[string] | null`), `primary_year` (`string | null`) y `date_label` (`string | null`).
- `ContemporarySceneRegenerationOutput`: variante contemporánea minimalista usada exclusivamente en `confesiones_venganza` (sin `primary_year`, `date_label` ni `evidence_bullets`) con `narration_text`, `chapter_title` (`string | null`) y `visual_prompt` (`string | null`).
- `ContemporaryBlockWriterOutput`: salida del redactor (Paso 2) en `confesiones_venganza`, con `narration_text`, `updated_rolling_summary`, `updated_active_props_and_setting`, `new_facts_or_names_introduced` y `used_imagery`. `BlockWriterOutput` hereda de este modelo y agrega `evidence_bullets` y `world_state` para el resto de los canales (mismo esquema que antes). El bloque del Acto 4 se pide en texto plano, sin `json_schema`: el código arma esta misma salida con la narración recibida, su última oración como resumen y la utilería del bloque anterior.
- `ContemporaryConfessionOutline` / `ContemporaryOutlineBlock`: schema JSON de outline contemporáneo minimalista enviado al LLM en `confesiones_venganza` (primero los cuatro campos obligatorios de `ConfessionLeads`: `protagonist_name`, `protagonist_gender` (`"F"` o `"M"`), `antagonist_name`, `antagonist_gender` (`"F"` o `"M"`), para que el modelo los decida antes que el título; después `working_topic`, `premise_archetype` opcional, `setting`, `core_angle`, `characters`, `relationship`, `conflict`, `timeline` cronológica estricta, `relative_timeline`, `modern_props`, `visual_anchors`, `blocks` con `time_anchor` y `foreshadowing_clues` opcionales) sin `story_bible`, `era_and_setting`, `fact_sheet.key_dates` ni campos de años/época, mapeado internamente a `ScriptBlueprint`.

### `02a_cast_bible.json` — `CastBible`

Ficha JSON compacta (< 15 líneas) generada antes de redactar las escenas en `confesiones_venganza` (también embebida en `ScriptBlueprint.cast_bible`), inyectada en todas las llamadas de generación, expansión y regeneración de escenas y auditada por `QA GATE SCRIPT-FINAL` para evitar mutación de personajes o contradicciones de género del narrador.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `protagonist_name` | `string \| null` | No (`null`) | Nombre de quien narra. La Etapa 01 lo copia de `ScriptBlueprint.confession_leads`. |
| `protagonist_gender` | `"F" \| "M" \| null` | No (`null`) | Género de quien narra, copiado del outline. Fija la pregunta de apertura ("¿Soy la mala…?" o "¿Soy el malo…?") y la concordancia de guion y títulos. Si falta (fichas anteriores), se deduce de `narrator_gender`. |
| `antagonist_gender` | `"F" \| "M" \| null` | No (`null`) | Género del antagonista, copiado del outline. |
| `narrator_gender` | `"male" \| "female"` | Sí | Literal exacto; define el género gramatical obligatorio del narrador en primera persona durante todo el episodio. |
| `narrator_role` | `string` | Sí | No vacía; rol exacto del narrador (ej. `"propietario del departamento y hermano menor"`). |
| `antagonist_name` | `string` | Sí | No vacía; nombre propio único y fijo del antagonista principal (ej. `"Sofía"`). |
| `antagonist_relation` | `string` | Sí | No vacía; vínculo único y fijo entre el narrador y el antagonista (ej. `"cuñada"`). |
| `supporting_characters` | `list[string]` | No (`[]`) | Máximo 4 elementos (2–3 recomendados); nombres fijos con rol breve de los únicos personajes secundarios permitidos. |
| `core_asset_or_conflict` | `string` | Sí | No vacía; bien, dinero o contrato en disputa especificando exactamente quién es dueño, inquilino o pagador. |
| `entities` | `list[CastEntity]` | No (`[]`) | Máximo 12. Tabla de entidades: `name` (no vacío) y `role` (`"protagonista" \| "antagonista" \| "empleador" \| "cliente" \| "tercero"`). Roles excluyentes: un nombre repetido en dos roles provoca un segundo intento de la ficha y, si persiste, conserva solo el de mayor prioridad (en el orden listado). También se reintenta, y después se descarta, una empresa sin nombre propio (`"Cliente1"`, `"Empresa Contable"`). `QA GATE SCRIPT-FINAL` bloquea con `confession_entity_collision` si la narración presenta como cliente al `empleador` o al antagonista. Las fichas anteriores sin este campo siguen siendo válidas. |
| `scene_beats` | `list[string]` | No (`[]`) | Resumen causal de 1 línea por escena en orden estricto. |

**La ficha obedece al outline:** tras generarla, la Etapa 01 pisa nombres y géneros con los de `confession_leads`, vuelve a agregar los personajes de `characters` que la ficha perdió (hasta el máximo de 4) y quita las empresas de relleno ("Abogados Gómez"). Si el LLM no devuelve una ficha válida, arma una mínima con esos datos.

**Auditoría de coherencia narrativa (`src/confession_coherence.py`, sin artefacto propio):** corre dentro de `run_script_console_qa_gate` en `SCRIPT-FINAL`, `PRE-TTS` y `PRE-RENDER`. Estas categorías son bloqueantes: `confession_gender_mismatch`, `confession_hook_repetition` (2 o más palabras clave del título de la tarjeta en la pregunta), `confession_illogical_hook`, `confession_abrupt_introduction`, `confession_cliche_company`, `confession_unintroduced_character`, `confession_channel_contradiction`, `confession_ambiguous_event` y `confession_broken_dialogue`. La Etapa 01 corrige sin LLM las que tienen una única solución y reescribe la escena para las demás (hasta 2 intentos); las Etapas 02 y 03 solo bloquean. `confession_unintroduced_character` y `confession_abrupt_introduction` se controlan también al escribir o regenerar cada bloque y se reparan reescribiendo solo la oración que falla (`_repair_confession_introductions`, hasta 2 intentos por control); si persisten, abortan.

### `02a_sleep_scene_bible.json` — `SleepSceneBible`

Contrato de estado fijo por episodio generado antes de redactar las secciones en `sleep_history` (también embebido en `ScriptBlueprint.sleep_scene_bible`) y pasado junto al último párrafo de la sección anterior en cada bloque nuevo.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `historical_setting` | `string` | Sí | No vacía; lugar y época concretos (ej. `"Renaissance Florence, 1482"`, `"Ancient Alexandria, 3rd Century BC"`). |
| `time_of_day` | `"dusk" \| "night" \| "pre-dawn"` | Sí | Literal exacto; siempre atardecer, noche o madrugada tranquila (prohibidos amaneceres, cielo azul brillante o `"long peaceful day ahead"`). |
| `location_progression` | `list[string]` | Sí | Entre **3 y 4** espacios físicos conectados con transiciones graduales y lógicas; cada elemento no vacío. |
| `sensory_palette` | `list[string]` | Sí | `min_length = 1`; detalles sensoriales, materiales, luz y sonido coherentes con la época y el horario nocturno. |
| `language` | `string` | No (`"en"`) | Código de idioma del canal (`min_length=2`, `max_length=10`, ej. `"en"`). |

### `02a_topic_lock.json` — candado de tema (artefacto auxiliar, no es un modelo Pydantic)

JSON plano `{"topic": string, "fingerprint": string}` escrito de forma atómica por `src/topic_guard.py` en `runs/{job_id}/`. `fingerprint` es el SHA-256 del tema efectivo normalizado (`custom_topic` o `niche`) + `language` + `channel_mode`. Si en una nueva ejecución el tema cambia (sin `--force`), la Etapa 01 descarta `02a_historical_card.json`, `02a_blueprint.json`, `02a_blocks_progress.json`, `02b_script_qa.json`, `01_source.json` y `02_script.json` antes de regenerar. Sin cambios de esquema en `src/models.py`.

**Validación de tema (Etapa 01 y antes del TTS en Etapa 02):** el título/tema solicitado (`custom_topic`) y al menos 2 entidades clave (`fact_sheet.entities`) deben aparecer en el guion y, en `archive_documentary` con `enable_doc_overlays`, en los textos de zócalos (`ARCHIVE LOG`) y su fuente (`02a_historical_card.json`). Si falla, la Etapa 01 reintenta 1 vez los bloques fuera de tema y luego falla el job con un error `TOPIC_MISMATCH`; la Etapa 02 falla con el mismo error sin sintetizar audio.

### `02a_blocks_progress.json` — `BlocksProgressDocument`

Progreso incremental de bloques redactados en el Paso 2 (`prompts/01b_block_writer.md` -> `BlockWriterOutput`) para permitir reanudación sin regenerar bloques previos.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `blocks` | `list[GeneratedBlockRecord]` | No (`[]`) | Cada registro contiene `block_index`, `title`, `purpose`, `narration_text`, `updated_rolling_summary`, `updated_active_props_and_setting`, `new_facts_or_names_introduced`, `used_imagery` (imágenes/objetos sensoriales ya utilizados en ese bloque), `evidence_bullets` (lista opcional de bullets concisos de 6–12 palabras completos para tarjetas `KEY EVIDENCE`, también presente en `BlockWriterOutput`) y `world_state` (`SleepWorldState \| null`, estado físico persistente para `sleep_history`, también presente en `BlockWriterOutput`). |

### `SleepWorldState`

Estado espacial y físico compacto y persistente pasado de la escena N a la escena N+1 en `sleep_history` (embebido opcionalmente en `BlockWriterOutput.world_state` y `GeneratedBlockRecord.world_state`) para evitar teletransportaciones de habitación/postura, cambios silenciosos de fuente de luz o vestimenta y repetición de motivos sensoriales cercanos.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `current_location` | `string` | Sí | No vacía; ubicación física exacta al cierre de la escena. |
| `current_posture` | `string \| null` | No (`last_physical_position`) | Postura física actual del oyente (ej. `"seated in the wooden armchair beside the hearth"`, `"lying beneath the wool blanket"`); si se omite, hereda `last_physical_position`. |
| `active_light_source` | `string \| null` | No (`lighting`) | Fuente de luz activa exacta en la escena (ej. `"single tallow candle on the hearth shelf"`, `"low oil lamp on the bedside table"`); si se omite, hereda `lighting`. |
| `used_sensory_motifs` | `list[string]` | No (`[]`) | Lista acumulada de frases sensoriales y sustantivos ya usados en escenas recientes (`"dimly lit by a single candle"`, `"crickets chirp"`, `"cool night air"`) usada como lista de exclusión temporal; cada elemento no vacío. |
| `clothing_worn` | `string` | Sí | No vacía; prendas/abrigo que lleva puestos el oyente (ej. `"woven wool cloak over linen tunic"`). |
| `time_of_night` | `string` | Sí | No vacía; momento de la noche (`"dusk"`, `"late evening"`, `"midnight"`, `"pre-dawn"`, etc.). |
| `weather` | `string` | Sí | No vacía; clima actual coherente con `environment_lock`. |
| `lighting` | `string` | Sí | No vacía; fuente y calidad de luz actual (ej. `"warm hearth embers and a single oil lamp"`). |
| `last_physical_position` | `string` | Sí | No vacía; postura y punto físico exacto desde el que debe iniciar la transición de la escena N+1. |

---

## 2b. `02b_script_qa.json` — `ScriptQAReport`

Reporte final de auditoría de continuidad y verificación de hechos generado en el Paso 3 (`prompts/01c_script_qa.md` + validación determinista en Python).

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `pass` (`passed`) | `bool` | Sí | Serializado como `"pass"` en JSON (`alias="pass"`, `populate_by_name=True`). |
| `severity` | `"none" \| "minor" \| "blocker"` | Sí | Literal exacto. |
| `issues` | `list[ScriptQAIssue]` | No (`[]`) | Cada issue tiene `block_index >= 1`, `type` (`continuity_reset \| prop_contradiction \| fact_hallucination \| tone_mismatch \| ai_cliche`), `quote` y `fix_instruction`. |
| `blocks_to_regenerate` | `list[integer]` | No (`[]`) | Índices de bloques marcados para regeneración selectiva. |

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
| `narration_text` | `string` | Sí | No vacía. En canales con `audio.dialogue_voice_shift` puede llevar etiquetas de segunda voz pegadas a la cita (`[VOZ_FEMENINA]"..."`, también `[VOZ_MASCULINA]`, `[ANTAGONISTA]` y `[VOZ_SECUNDARIA]`). Solo las lee el segmentador de TTS: QA, alineación, subtítulos, video y metadatos usan el texto sin etiquetas. En `confesiones_venganza` con 5 escenas o más, el Acto 4 (la penúltima si hay `narrator_outro`, la última con 5) lleva 2 párrafos que empiezan con `Actualización:` y `Segunda actualización[, salto temporal]:`; la etapa `script` normaliza las variantes a esas formas. |
| `visual_prompt` | `string` | Sí | No vacía. |
| `mood` | `string` | Sí | No vacía. |
| `environment` | `string \| null` | No (`null`) | Si está presente, no vacía; etiqueta temática de escenario heredada del blueprint o inferida para filtrar b-roll, escenas procedurales y miniaturas. |
| `pause_after_ms` | `integer` | No (`600`) | `>= 0`. |
| `evidence_bullets` | `list[string]` | No (`[]`) | Lista opcional de bullets concisos y completos (8–18 palabras cada uno, sin cortes ni preposiciones colgantes) para tarjetas `KEY EVIDENCE`. |
| `primary_year` | `string \| null` | No (`null`) | Si está presente, no vacía; año principal o rango temporal único de la escena (ej. `"1947"` o `"1940–1952"`) usado como fuente de verdad compartida por HUD y tarjetas visuales. |
| `date_label` | `string \| null` | No (`null`) | Si está presente, no vacía; etiqueta de fecha completa o rango de la escena (ej. `"JUNE 5, 1947"` o `"1940–1952"`) unificada entre HUD, encabezado y tarjetas. |

**Invariantes:**
- `scenes` no puede estar vacía.
- Los `scene_id` deben ser únicos, estrictamente crecientes y secuenciales comenzando en `1` (`1, 2, ..., N`).

### `02_script_qa_report.json` — reporte auxiliar de QA pre-TTS (artefacto auxiliar, no es un modelo Pydantic)

JSON plano escrito de forma atómica al finalizar la Etapa 01 (`prompts/01f_script_preflight_qa.md`) en `runs/{job_id}/02_script_qa_report.json`: `{"status": "applied" | "fallback", "qa_fixes_applied": [...], "tts_pronunciation_flags": [...], "error"?: string}`. Almacena los arreglos y banderas de pronunciación devueltos por el editor pre-flight sin contaminar el esquema estricto de `02_script.json`. Si el QA devuelve JSON malformado o falla la validación de `ScriptDocument`, el stage mantiene el `02_script.json` original (`status: "fallback"`) y registra un `WARNING`.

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
| `voice_clean_path` | `string` | Sí | No vacía. WAV mono a 24 kHz (frecuencia del TTS); es la pista que alinea Whisper. |
| `master_audio_path` | `string` | Sí | No vacía. WAV mono a 48 kHz (`MASTER_SAMPLE_RATE`), con la misma duración que la voz limpia. |
| `duration_sec` | `float` | Sí | `> 0`. |
| `lufs_measured` | `float` | Sí | `<= 0.0`. |
| `selected_music_file` | `string \| null` | No (`null`) | Si está presente, no vacía; nombre de archivo de la pista de música seleccionada de `audio.music_dir` (ej. `"lukrembo_biscuit.mp3"`). |
| `title_intro_end_ms` | `integer \| null` | No (`null`) | Si está presente, `>= 0`; timestamp exacto en milisegundos de fin de la lectura del título introductorio (usado para sincronizar la tarjeta inicial y suprimir subtítulos mientras se lee). `null` si el título no se lee. |
| `hook_end_sec` | `float \| null` | No (`null`) | Si está presente, `>= 0.0`; fin en segundos de la tarjeta inicial. Si se lee el título, es `title_intro_end_ms` + la pausa de 450 ms: sin CTA coincide con el inicio de la Escena 1. Si no (jobs de `confesiones_venganza` con `enable_title_intro: false`), es el fin hablado de la pregunta de apertura de la Escena 1 (acotado a 3–12 s) y se completa tras alinear la voz. |
| `update_timestamps` | `list[[float, float]]` | No (`[]`) | Lista de intervalos `[start_sec, end_sec]` de cada placa visual `ACTUALIZACIÓN` de `1.6 s`. La etapa `audio` los completa tras alinear la voz: la placa entra con el SFX, en el hueco previo al anuncio hablado (también a mitad de escena). Nunca suprime ni recorta subtítulos. |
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
- El archivo final que escribe la etapa `audio` contiene exactamente los tokens de `02_script.json` (Whisper solo aporta anclas temporales), con `start_ms < end_ms` y `words[i].end_ms <= words[i + 1].start_ms`. El título/CTA introductorio no se incluye.
- En `confesiones_venganza`, las palabras son las de `build_spoken_script(02_script.json)`, es decir, el texto que se sintetiza (`tts_text`): siglas, símbolos, monedas y porcentajes van como se pronuncian (`CEO` -> `director general`, `&` -> `y`). `02_script.json` no cambia.
- En `confesiones_venganza`, ese texto hablado nunca se muestra. `04_subtitles.ass`, `05_captions.srt` y la tarjeta inicial salen de `build_display_script(02_script.json)` (`display_text`, en `src/display_text.py`): texto original, con edades, plazos, horas, montos y porcentajes en cifras aunque el guion los traiga en letras (`28 años`, `3:00 a.m.`, `$250,000`, `60%`). `build_display_timestamps` les pasa los tiempos de este archivo, y la cobertura de subtítulos se valida contra el texto de pantalla.
- Reglas de los subtítulos de `confesiones_venganza`: ningún cue de 1 palabra, salvo que la aíslen silencios de más de 0.9 s; comillas abiertas y cerradas en cada cue; palabra activa en amarillo `#FFD60A` si habla quien narra y en cian `#4DE1FF` si habla otro personaje (mismo reparto que `src/dialogue_voices.py`); la supresión durante la tarjeta nunca pasa del inicio de la primera escena.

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
| `title_options` | `list[string]` | Sí | Longitud exacta de **5** elementos; cada string no vacía. En `confesiones_venganza`, `src/metadata_gen.py` exige además 35–75 caracteres, sujeto claro, género de `protagonist_gender` y ningún dato del desenlace. |
| `selected_title_index` | `integer` | Sí | `0 <= selected_title_index <= 4`. |
| `description` | `string` | Sí | No vacía. En `confesiones_venganza` el orden es fijo: gancho de 2 líneas, capítulos `MM:SS`, 3–5 hashtags, créditos y aviso de ficción en la última línea. |
| `chapters` | `list[Chapter]` | No (`[]`) | Si no está vacía: primer capítulo con `start_sec == 0` y `start_sec` estrictamente creciente. En `confesiones_venganza`, títulos en minúscula normal (sentence case), sin etiquetas de estructura interna ni spoilers. |
| `tags` | `list[string]` | No (`[]`) | Cada elemento no vacío. |
| `thumbnail_eyebrow` | `string \| null` | No (`null`) | Dato concreto del episodio de 2 a 5 palabras para el badge superior de la miniatura (ej. `"1845 · 129 MEN VANISHED"`); si está presente, no vacía. |
| `thumbnail_hook` | `string \| null` | No (`null`) | Texto corto para la miniatura seleccionada (2–4 palabras en documental, 2–3 en sleep o 2–4 palabras en `confesiones_venganza`, sin repetir el título y con cifras que existan en el guion, según `resolve_hook_word_limits` en `src/metadata_gen.py`, sincronizado con `thumbnail_variants[selected_thumbnail_index].hook_text`); si está presente, no vacía. |
| `thumbnail_highlight_span` | `string \| null` | No (`null`) | Frase marcada dentro de `thumbnail_hook` para resaltado en rojo/amarillo en las plantillas de `confesiones_venganza` (ej. `"VENDÍ TODO"`). |
| `thumbnail_hooks` | `list[string]` | No (`[]`) | Lista de hasta 3 hooks psicológicamente distintos para las variantes de miniatura; cada elemento no vacío. |
| `thumbnail_anchor_entities` | `list[string]` | No (`[]`) | Sustantivos/entidades verificadas del `fact_sheet` o título que anclan la miniatura al episodio; cada elemento no vacío. |
| `thumbnail_bg_prompt` | `string \| null` | No (`null`) | Prompt técnico en inglés para generar el fondo 16:9 de la miniatura; si está presente, no vacía. |
| `thumbnail_path` | `string` | Sí | No vacía. |
| `thumbnail_params` | `ThumbnailParams \| null` | No (`null`) | Parámetros opcionales guardados por Thumbnail Studio (`template_id`, `subtitle_badge`, `accent_color`, `background_path`). |
| `thumbnail_variants` | `list[ThumbnailVariantMeta]` | No (`[]`) | Variantes de miniatura generadas automáticamente en Etapa 04 (`thumb_variants/variant_1..3.png`). |
| `selected_thumbnail_index` | `integer` | No (`0`) | Índice `>= 0` de la variante activa; si `thumbnail_variants` no está vacía, debe ser `< len(thumbnail_variants)`. |
| `selected_music_file` | `string \| null` | No (`null`) | Si está presente, no vacía; nombre de archivo de la pista seleccionada de `audio.music_dir` usado para atribución automática desde `credits.json`. |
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
| `tagline` | `string \| null` | No (`null`) | Eslogan opcional del canal; si está presente, no vacía (usado para rechazar eslóganes en `thumbnail_eyebrow`). |
| `description` | `string \| null` | No (`null`) | Descripción opcional del canal; si está presente, no vacía (usado para rechazar texto genérico del canal en `thumbnail_eyebrow`). |
| `expected_youtube_handle` | `string \| null` | No (`null`) | Handle `@canal` esperado en YouTube para validar la cuenta OAuth conectada; si está presente, no vacía. |
| `channel_mode` | `"sleep_history" \| "archive_documentary" \| "relatos_nocturnos" \| "confesiones_venganza"` | No (`"archive_documentary"`) | Modo editorial del canal inyectado como `{{channel_mode}}` en las plantillas de guion y packaging. |
| `language` | `string` | Sí | No vacía, longitud entre 2 y 10. |
| `niche` | `string` | Sí | No vacía. |
| `source` | `SourceConfig` | Sí | Ver abajo. |
| `script` | `ScriptConfig` | No (`ScriptConfig()`) | Ver abajo. |
| `llm` | `LLMConfig` | Sí | Ver abajo. |
| `tts_provider` | `"edge" \| "kokoro" \| "elevenlabs" \| "openai" \| null` | No (`null`) | Selector opcional de proveedor TTS a nivel de canal (`"kokoro"` por defecto en `tts.provider`, o `"edge"`). Si se define, sincroniza `tts.provider`. |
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
| `target_words` | `integer \| null` | No (`null`) | Si está presente, `>= 1` y dentro de `[min_words, max_words]` cuando estén definidos. Objetivo explícito de palabras calibrado por idioma/canal. |
| `wpm` | `float \| null` | No (`null`) | Si está presente, `0 < wpm <= 300.0`. Palabras por minuto efectivas calibradas por idioma y voz del canal (ej. ~119–144 WPM en español). |
| `min_words` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. |
| `max_words` | `integer \| null` | No (`null`) | Si está presente, `>= 1` y `>= min_words` cuando ambos se definen. |
| `min_scenes` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. |
| `max_scenes` | `integer \| null` | No (`null`) | Si está presente, `>= 1` y `>= min_scenes` cuando ambos se definen. |
| `banned_cliches` | `list[string]` | No (`[]`) | Lista configurable por canal de frases cliché prohibidas (matching case-insensitive). |
| `banned_names` | `list[string]` | No (`[]`) | Lista configurable por canal de nombres cliché/LLM prohibidos (ej. `"Elena Vasquez"`, `"Vance"`). En `confesiones_venganza`, `src/confession_names.py` los pasa a los prompts de outline y ficha junto con nombres sugeridos, y reemplaza sin LLM los de personas en el outline, la `CastBible` y las escenas por un nombre libre del mismo género. No cambia empresas ni un nombre que venga en `custom_topic`. |
| `forbidden_patterns` | `list[string]` | No (`[]`) | Lista configurable por canal de patrones regex prohibidos (Cross-Genre Guard, ej. efemérides `< 1990` o lenguaje enciclopédico en confesiones). |
| `forbidden_topics` | `list[string]` | No (`[]`) | Lista configurable por canal de temas/términos prohibidos (matching case-insensitive con límite de palabra, ej. `"Titanic"`, `"Tlatelolco"`, `"Tratado de"`, `"paperbacks"`). |
| `max_same_starter_ratio` | `float` | No (`0.4`) | `0.0 <= max_same_starter_ratio <= 1.0`. Proporción máxima permitida de oraciones en una escena que arrancan con el mismo patrón inicial (`en`: palabra/artículo inicial; `es`: bigrama/trigrama cuando abre con artículo/preposición). |
| `min_dialogue_ratio` | `float \| null` | No (`null`) | Si está presente, `0.0 <= min_dialogue_ratio <= 1.0`. Proporción objetivo de palabras en diálogo directo (entre comillas) del guion en `confesiones_venganza`. Se mide con las citas ya unificadas en `"..."` y sin `narrator_outro` ni separadores puros. Si el guion queda por debajo de este valor, la etapa `script` reescribe hasta 3 escenas antes del QA gate final. El gate solo rechaza por debajo del piso duro `max(0.18, min_dialogue_ratio - 0.03)`, que nunca supera el objetivo: con `0.22`, el piso es 19%. Entre el piso y el objetivo es un aviso. Los Actos 2, 3 y 4 apuntan a 1.6, 1.4 y 1.2 veces este valor (35%, 31% y 26% con `0.22`) para compensar las escenas narrativas. No se exige en `--test-mode`. |
| `narrative_tense` | `"past" \| "present" \| null` | No (`null`) | Tiempo verbal único obligatorio por escena (ej. `"past"` en `relatos_nocturnos_es`) validado por el QA determinista. |
| `pov_mode` | `"second_person_pure" \| "third_person_intimate" \| null` | No (`null`) | Modo estricto de perspectiva para `sleep_history`: `"second_person_pure"` prohíbe un protagonista paralelo en 3.ª persona; `"third_person_intimate"` prohíbe `you/your` y limita el nombre completo del protagonista a máx. 1 vez cada 3 escenas. |
| `disable_historical_anchors` | `bool` | No (`false`) | Si es `true` (o en canales `confesiones_venganza`), desactiva por completo `historical_card`/anclas históricas, fechas históricas y reglas enciclopédicas. |

### `LLMConfig`

Prioridad del modelo: `prose_model` / `structured_model` del canal > `LLM_PROSE_MODEL` / `LLM_STRUCTURED_MODEL` > `model` del canal > `LLM_DEFAULT_MODEL`. Las etapas `script` y `package` loguean al iniciar el proveedor y el modelo efectivos de cada paso y su origen.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `provider` | `string` | Sí | No vacía. Informativo: el endpoint real lo define `LLM_BASE_URL`; si no coinciden, se loguea un warning. |
| `model` | `string \| null` | No (`null`) | Si está presente, no vacía. Si es `null`, delega en `LLM_DEFAULT_MODEL` de `.env`. |
| `structured_model` | `string \| null` | No (`null`) | Opcional. Modelo especializado para tareas JSON (`story_bible`, `outline`, metadata). Si es `null`, usa `LLM_STRUCTURED_MODEL` con fallback a `model` / `LLM_DEFAULT_MODEL`. |
| `prose_model` | `string \| null` | No (`null`) | Opcional. Modelo especializado para redacción y reescritura de prosa narrada. Si es `null`, usa `LLM_PROSE_MODEL` con fallback a `model` / `LLM_DEFAULT_MODEL`. |
| `temperature` | `float` | No (`0.7`) | `0.0 <= temperature <= 2.0`. |
| `max_tokens` | `integer \| null` | No (`null`) | Si está presente, `>= 1`. Límite base de tokens de salida para JSON de múltiples escenas; las llamadas de una sola escena usan un presupuesto propio de ~2000–2500. |
| `num_ctx` | `integer \| null` | No (`null`) | Si está presente, `>= 1024`. Ventana de contexto para endpoints locales (Ollama). Nunca supera el techo `OLLAMA_MAX_NUM_CTX` / `OLLAMA_CONTEXT_LENGTH` (default `8192` en modelos >= 12B). |

### `TTSConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `provider` | `"edge" \| "kokoro" \| "elevenlabs" \| "openai"` | No (`"kokoro"`) | Literal exacto. `"kokoro"` por defecto (local ONNX); `"edge"` usa `edge-tts` con fallback automático al preset equivalente de Kokoro ante errores de red o rate-limit. |
| `voice` | `string` | Sí | No vacía. |
| `speed` | `float` | No (`1.0`) | `0.25 < speed <= 4.0`. |
| `pitch` | `string \| null` | No (`null`) | Ajuste opcional de tono para Edge-TTS con patrón `^[+-]\d{1,3}(?:Hz\|st\|%)$` (ej. `"-4Hz"` para voz más grave y cálida en `Relatos Nocturnos`). |
| `voice_pool` | `list[string]` | No (`[]`) | Lista opcional de hasta 3 voces no vacías y sin duplicados para rotación de narradores del canal. |
| `voice_rotation` | `"fixed" \| "round_robin" \| "random"` | No (`"fixed"`) | Literal exacto. Si es `"fixed"` o `voice_pool` está vacío, siempre se usa `voice`. |
| `pacing_profile` | `"auto" \| "sleep_history" \| "archive_documentary" \| "audiobook" \| "uniform"` | No (`"auto"`) | Perfil de pausas orgánicas entre oraciones, párrafos y escenas (`"auto"` deriva de `channel_mode`; `"audiobook"` usa 250 ms en oración/cláusula, 500 ms en cambio de párrafo y 900 ms antes de bloques de `"Actualización"`). |
| `sentence_pause_ms_range` | `[int, int] \| null` | No (`null`) | Rango opcional `[min_ms, max_ms]` para pausas entre oraciones (`0 <= min_ms <= max_ms <= 10000`). |
| `paragraph_pause_ms_range` | `[int, int] \| null` | No (`null`) | Rango opcional `[min_ms, max_ms]` para pausas entre párrafos (`0 <= min_ms <= max_ms <= 10000`). |
| `scene_pause_ms_range` | `[int, int] \| null` | No (`null`) | Rango opcional `[min_ms, max_ms]` para pausas entre escenas (`0 <= min_ms <= max_ms <= 10000`). |
| `emphasis_pause_ms_range` | `[int, int] \| null` | No (`null`) | Solo perfil `"audiobook"`. Pausa al entrar o salir de un diálogo y antes o después de un giro (`"Pero entonces..."`), con los mismos límites que las demás. Entre réplicas de un mismo diálogo rige `sentence_pause_ms_range`. Con `null`, no hay énfasis. |
| `update_pause_ms_range` | `[int, int] \| null` | No (`null`) | Solo perfil `"audiobook"`. Pausa antes de un bloque de `"Actualización"` (el SFX, si está activo, suena después). Con `null`, 700 ms. |
| `chunk_words_range` | `[int, int] \| null` | No (`null`) | Solo perfil `"audiobook"`. Palabras por fragmento de síntesis (`3 <= min < max <= 60`). Divide las oraciones que superan `max` en puntuación interna o antes de una conjunción; es un objetivo: una oración corta o sin corte natural queda entera. No cambia palabras ni subtítulos. |
| `dialogue_speed_factor` | `float` | No (`1.0`) | `0.85 <= dialogue_speed_factor <= 1.15`. Multiplica la velocidad de los fragmentos que son mayormente cita (ej. `0.97` = 3% más lento). Vale para Edge y Kokoro. |
| `kokoro` | `KokoroVoiceConfig \| null` | No (`null`) | Voz local del canal. Se usa si `provider` es `"kokoro"` y `voice` es una voz de Edge (`...Neural`), y como reserva de esa voz si Edge falla. Una voz de Kokoro puesta en `voice` tiene prioridad. Ver abajo. |
| `punchline_pause_ms_range` | `[int, int] \| null` | No (`null`) | `0 <= min_ms <= max_ms <= 10000`. Solo con `"audiobook"`: pausa antes y después de réplicas fuertes (con emoción, o del antagonista en la Escena 1), giros y remates de párrafo de hasta 8 palabras. Tope real 700 ms. Entre una réplica fuerte y su acotación la pausa es de 350 ms. |
| `voices_by_gender` | `dict["F" \| "M", GenderVoices]` | No (`{}`) | Vacío o con los dos géneros. En `confesiones_venganza`, el narrador usa siempre una voz del género del protagonista (`CastBible.protagonist_gender` o, si falta, `narrator_gender`); `voice` se respeta solo si ya es de ese género. Con este campo, cada personaje tiene su propia voz (ver `GenderVoices`) y `audio.secondary_voice` no se usa. |
| `emotion_prosody` | `dict["burlon" \| "frio" \| "enojado" \| "quebrado" \| "susurro", SpeechProsody]` | No (`{}`) | Ajuste de cada réplica según su acotación (`con una sonrisa burlona`, `gritó`). |
| `age_prosody` | `dict["joven" \| "adulto" \| "mayor", SpeechProsody]` | No (`{}`) | Ajuste según la edad del personaje, deducida del parentesco o de `N años`. Se suma al de emoción. |
| `pronunciation_overrides` | `dict[string, string]` | No (`{}`) | Diccionario opcional `{término: pronunciación}` aplicado exclusivamente al texto enviado al motor TTS (sin alterar `02_script.json`, subtítulos ni visuales; en `confesiones_venganza` usar solo respeldeos de la misma palabra, porque los subtítulos no los muestran); se combina sobre `config/pronunciation_overrides.yaml` teniendo prioridad los overrides del canal. |

Los nueve campos anteriores a `pronunciation_overrides` y `audio.enable_card_sfx` solo entran en el hash de la etapa `tts` si difieren de su valor por defecto, para no invalidar jobs anteriores.

### `GenderVoices`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `narrator` | `string` | Sí | Voz de Edge del narrador de ese género. |
| `secondary` | `list[string]` | Sí | 1 a 6 voces de Edge, distintas entre sí y de `narrator`. Se reparten en orden: la primera es para el antagonista de ese género. |
| `kokoro` | `KokoroVoiceConfig \| null` | No (`null`) | Narrador local de ese género. Si es `null`, vale `tts.kokoro`. |
| `kokoro_secondary` | `list[string]` | No (`[]`) | Hasta 6 voces locales distintas, para jobs con Kokoro y como reserva de `secondary` si Edge falla. |

### `SpeechProsody`

Edge TTS no acepta estilos ni emociones SSML: el tono se aproxima con estos tres ajustes. Kokoro los aplica por remuestreo y ganancia.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `speed_factor` | `float` | No (`1.0`) | `0.8 <= speed_factor <= 1.2`. Multiplica la velocidad de la réplica. |
| `pitch_hz` | `integer` | No (`0`) | `-25 <= pitch_hz <= 25`. |
| `volume_pct` | `integer` | No (`0`) | `-40 <= volume_pct <= 40`. |

### `KokoroVoiceConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `voice` | `string \| null` | Uno de los dos | Voz simple o preset de Kokoro (ej. `"em_alex"`, `"es_nocturno_grave"`). Excluyente con `voice_blend`. |
| `voice_blend` | `dict[string, float]` | Uno de los dos | Mezcla de al menos 2 voces `{voz: peso}`, `0 < peso <= 1`. Los pesos se normalizan. |
| `speed` | `float` | No (`1.0`) | `0.5 <= speed <= 2.0`. Reemplaza a `tts.speed` cuando se usa esta voz como motor principal. |
| `pitch_semitones` | `float` | No (`0.0`) | `-3.0 <= pitch_semitones <= 3.0`. Tono del narrador (no de la segunda voz), por remuestreo y sin cambiar la duración. |
| `lang_variant` | `"es" \| "es-419" \| null` | No (`null`) | Fonemas de espeak: `"es-419"` sesea (Latinoamérica); `"es"` o `null` cecean (España). |
| `pronunciation_overrides` | `dict[string, string]` | No (`{}`) | Respeldeos que solo oye Kokoro (ej. `Reddit: Rédit`); tienen prioridad sobre `tts.pronunciation_overrides` y nunca llegan a los subtítulos. |

### `AudioConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `ambient_track` | `string \| null` | No (`null`) | Si está presente, no vacía. |
| `ambient_db` | `float` | No (`-24.0`) | `<= 0.0`. Fallback retrocompatible si `music_gain_db_under_voice` es `null`. |
| `target_lufs` | `float` | No (`-16.0`) | `-36.0 <= target_lufs <= 0.0`. Fallback retrocompatible si `target_voice_lufs` es `null`. |
| `target_voice_lufs` | `float \| null` | No (`null`) | Si está presente, `-36.0 <= target_voice_lufs <= 0.0`. Objetivo de sonoridad para la pista de voz (ej. `-15.0`). |
| `music_gain_db_under_voice` | `float \| null` | No (`null`) | Si está presente, `<= 0.0`. Ganancia en dB de la cama musical bajo la voz (ej. `-26` a `-30` dB en `sleep_history`, `-23` a `-26` dB en `archive_documentary`). En `confesiones_venganza` (o `music_mode="lofi"`) es relativa a la sonoridad medida de cada pista: antes del ducking, la música queda a esa distancia de la voz. |
| `enable_ducking` | `bool` | No (`true`) | Habilita compresión dinámica `sidechaincompress` de la música usando la pista de voz como sidechain. |
| `voice_postprocess_profile` | `"auto" \| "sleep_warm" \| "documentary_clear" \| "edge_broadcast" \| "audiobook_clean" \| "none"` | No (`"auto"`) | Perfil de post-procesamiento FFmpeg sobre la voz antes de `loudnorm` (`"auto"` usa `"sleep_warm"` en `sleep_history`, `"audiobook_clean"` en `confesiones_venganza` y `"documentary_clear"` en `archive_documentary`; `"audiobook_clean"` aplica `highpass=f=80`, compresión suave ratio 3:1, de-esser ligero en 6.5 kHz y normalización `-16 LUFS` / `-1.5 dBTP`). |
| `flatten_music_dynamics` | `bool \| null` | No (`null`) | Si es `true` (o `null` en `sleep_history`), aplica compresión y limitador sobre la pista musical para aplanar crescendos antes de atenuar su volumen. |
| `ambient_bed_track` | `string \| null` | No (`null`) | Lecho ambiental continuo opcional ultra suave: ruta a archivo de audio (loopeado con crossfade `acrossfade`), `"auto"` (coherente con la escena/entorno) o preset procedural `"fireplace"`, `"wind"`, `"rain"`, `"night"`, `"hum"`, `"white_noise"` u `"ocean"`. |
| `ambient_bed_db` | `float` | No (`-34.0`) | `<= 0.0`. Ganancia en dB del lecho ambiental continuo respecto a la voz (ej. `-26` a `-30` dB en `sleep_history`). |
| `music_dir` | `string \| null` | No (`null`) | Carpeta opcional de pistas musicales de fondo por canal (ej. `"assets/music/confesiones"` para pistas Lo-Fi chill en loop con crossfade). |
| `music_mode` | `"default" \| "lofi" \| "none" \| null` | No (`"default"`) | Modo de cama musical del canal (`"default"` conserva el comportamiento estándar del canal; `"lofi"` usa cama Lo-Fi chill en loop con crossfade y sidechain ducking; `"none"` desactiva completamente la música para estilo limpio tipo TK - Stories). |
| `music_loop_crossfade_sec` | `float` | No (`3.0`) | `0.0 <= music_loop_crossfade_sec <= 10.0`. Duración en segundos del crossfade al loopeo de música de fondo. |
| `enable_title_intro` | `bool` | No (`false`) | Si es `true`, sintetiza un clip dedicado para el título exacto al inicio (`0:00`) + pausa limpia de 450 ms y registra `title_intro_end_ms` en `03_audio_manifest.json`. En `confesiones_venganza_es` está en `true`: la voz lee el mismo título que muestra la tarjeta, sin subtítulos, y la narración arranca cuando la tarjeta se va. Si el título cambia, el clip se vuelve a sintetizar sin `--force`. |
| `enable_intro_cta` | `bool` | No (`false`) | Si es `true` (junto con `enable_title_intro`), agrega un micro-CTA breve de ~4s tras el título antes del relato. |
| `intro_cta_text` | `string \| null` | No (`null`) | Texto opcional del micro-CTA introductorio (por defecto `"Antes de empezar, suscríbete para nuevas historias todos los días."`). |
| `enable_update_sfx` | `bool` | No (`false`) | Si es `true`, inserta una pausa de 900 ms y un SFX sutil de transición (swoosh/chime suave) antes de cada bloque de `"Actualización"`. |
| `enable_card_sfx` | `bool` | No (`false`) | Requiere `enable_title_intro` y `visual.intro_card_enabled`. Agrega un soplo suave al entrar y al salir la tarjeta inicial. Suena solo en `03_master.wav`; la voz arranca 250 ms después, y ese margen ya está incluido en `title_intro_end_ms`. |
| `dialogue_voice_shift` | `bool` | No (`false`) | Si es `true`, activa la diferenciación vocal de citas de personajes secundarios mediante `secondary_voice` o micro-variación natural. |
| `secondary_voice` | `string \| null` | No (`null`) | Voz secundaria opcional, usada solo si `tts.voices_by_gender` está vacío. Lee **todas** las citas etiquetadas en el guion, sea cual sea la etiqueta; los prompts de `confesiones_venganza` solo piden `[VOZ_FEMENINA]`, así que debe ser una voz femenina. Si el job usa Kokoro, una voz de Edge se traduce a su equivalente local. |
| `music_style_hint` | `string \| null` | No (`null`) | Etiqueta descriptiva opcional del estilo musical esperado para el canal (si está presente, no vacía). |

### `VisualConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `mode` | `"scenes" \| "atmosphere"` | Sí | Literal exacto. |
| `resolution` | `string` | Sí | Patrón `^\d{3,5}x\d{3,5}$`. |
| `fps` | `integer` | No (`30`) | `1 <= fps <= 120`. |
| `subtitles_enabled` | `bool \| null` | No (`null`) | Interruptor maestro por canal para habilitar o desactivar el quemado de subtítulos desde el YAML (si se define, tiene prioridad sobre `burn_subtitles` y `enable_subtitles`; ej. `false` en `Relatos Nocturnos`). |
| `enable_subtitles` | `bool` | No (`true`) | Booleano (fallback retrocompatible cuando `subtitles_enabled` y `burn_subtitles` son `null`). |
| `burn_subtitles` | `bool \| null` | No (`null`) | Controla si los subtítulos ASS se queman en el video como último filtro antes del encode (`true` por defecto en canales `archive_documentary`, `false` en `sleep_history`, salvo que `subtitles_enabled` indique lo contrario). `05_captions.srt` se exporta siempre; si `should_burn_subtitles=true` y el `.ass`/`.srt` falta o tiene 0 diálogos, el render falla explícitamente. |
| `subtitle_style` | `string \| null` | No (`null`) | Si está presente, no vacía. |
| `image_provider` | `string \| null` | No (`null`) | Si está presente, no vacía. Obligatoria cuando `mode == "scenes"`. |
| `loop_asset` | `string \| null` | No (`null`) | Si está presente, no vacía. Archivo opcional dentro de `assets/loops/` (ej. `"assets/loops/rain.mp4"` o `"rain.mp4"`) usado en modo `atmosphere`; `null` selecciona automáticamente según época/atmósfera del blueprint. |
| `fallback_loop_asset` | `string \| null` | No (`null`) | Si está presente, no vacía. Loop seguro dentro de `assets/loops/` usado cuando no hay match de época o el `loop_asset` es incompatible con `era_and_setting`. |
| `gameplay_backgrounds_dir` | `string \| null` | No (`null`) | Carpeta opcional de clips de gameplay/fondos dinámicos por canal (ej. `"assets/backgrounds/confesiones"`) con filtro `eq`+`vignette` en `confesiones_venganza`. El orden de los clips y los tramos (35–45 s, nunca desde el segundo 0 ni fuera de la duración real) se derivan del `job_id`: el mismo job siempre produce el mismo fondo. Los tramos se unen con `xfade` de 0.35 s, también en los cortes que el clip ya trae grabados, sin cambiar la duración total. |
| `gameplay_crop_margin_pct` | `float` | No (`0.0`) | `0.0 <= gameplay_crop_margin_pct <= 0.15`. Margen proporcional opcional de recorte perimetral para eliminar HUD o carteles de servidor en clips de gameplay. |
| `intro_card_enabled` | `bool` | No (`false`) | Si es `true`, muestra la tarjeta inicial solo de `0.0` a `hook_end_sec`, suprimiendo subtítulos únicamente si en ese tramo se lee el título; si es `false`, arranca directo con subtítulos desde `0.0s`. |
| `intro_card_theme` | `"light" \| "dark"` | No (`"dark"`) | Tema visual de la tarjeta inicial estilo post viral (`"light"` tipo TK - Stories con resaltado rojo `#D90429`; `"dark"` limpio con resaltado amarillo `#FFD60A`). |
| `rotation_clip_count` | `integer \| null` | No (`null`) | Si está presente, `1 <= rotation_clip_count <= 20`. Cantidad base de segmentos visuales (en `archive_documentary` largos se subdivide automáticamente en segmentos de `doc_segment_min_sec`–`doc_segment_max_sec`). |
| `crossfade_sec` | `float` | No (`1.5`) | `0.0 <= crossfade_sec <= 6.0`. Duración del crossfade suave entre clips/escenas (`0.6`–`1.0`s en `archive_documentary`, `4.0`–`6.0`s en `sleep_history`). |
| `doc_segment_min_sec` | `float` | No (`6.5`) | `3.0 <= doc_segment_min_sec <= 18.0`. Duración mínima objetivo por segmento visual en `archive_documentary`. |
| `doc_segment_max_sec` | `float` | No (`10.0`) | `5.0 <= doc_segment_max_sec <= 20.0` y `>= doc_segment_min_sec`. Duración máxima objetivo por segmento visual en `archive_documentary` (los gráficos vectoriales estáticos/de movimiento mínimo se acotan estrictamente a `<= 10.0s`). |
| `enable_doc_overlays` | `bool` | No (`true`) | Habilita placas minimalistas opcionales de fecha/lugar o citas de transmisión en `archive_documentary`. |
| `sleep_dim_start_sec` | `float` | No (`300.0`) | `>= 0.0`. Segundo en que inicia el oscurecimiento gradual (`sleep dim`) en `sleep_history` (minuto 5 por defecto). |
| `sleep_dim_end_sec` | `float` | No (`600.0`) | `>= sleep_dim_start_sec`. Segundo en que concluye el oscurecimiento gradual en `sleep_history` (minuto 10 por defecto). |
| `sleep_dim_max_opacity` | `float` | No (`0.55`) | `0.0 <= sleep_dim_max_opacity <= 0.9`. Opacidad máxima del velo oscuro gradual en `sleep_history`. |
| `qa` | `VideoQAConfig` | No (`VideoQAConfig()`) | Umbrales configurables por canal para la verificación visual y técnica post-render (`05_visual_qa.json` + `contact_sheet.jpg`). |

#### `VideoQAConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `enabled` | `bool` | No (`true`) | Habilita la verificación visual automática al final de `03_video.py`. |
| `min_mean_luma` | `float` | No (`6.0`) | `0.0 <= min_mean_luma <= 255.0`. Luminancia media mínima en frames de contenido (`t=15s`, `50%`, `85%`). |
| `min_std_luma` | `float` | No (`4.5`) | `0.0 <= min_std_luma <= 128.0`. Desviación estándar mínima de luminancia en frames de contenido. |
| `min_entropy` | `float` | No (`2.2`) | `0.0 <= min_entropy <= 8.0`. Entropía de Shannon mínima en frames de contenido. |
| `expect_intro_card` | `bool \| null` | No (`null`) | Si es `null`, se infiere del `channel_mode` (`true` para `sleep_history`, `relatos_nocturnos` y `confesiones_venganza`; `false` para `archive_documentary`). |
| `intro_min_mean_diff` | `float` | No (`3.0`) | `0.0 <= intro_min_mean_diff <= 255.0`. Diferencia media mínima de píxeles entre `t=2s` y `t=15s`. |
| `intro_max_psnr` | `float` | No (`34.0`) | `0.0 <= intro_max_psnr <= 100.0`. PSNR máximo permitido entre `t=2s` y `t=15s`. |
| `intro_center_min_std` | `float` | No (`6.0`) | `0.0 <= intro_center_min_std <= 128.0`. Desviación estándar mínima en la zona central de la placa inicial (`t=2s`). |
| `intro_center_min_bright_ratio` | `float` | No (`0.004`) | `0.0 <= intro_center_min_bright_ratio <= 1.0`. Proporción mínima de píxeles legibles de texto en la zona central de `t=2s`. |
| `motion_min_mean_diff` | `float` | No (`1.2`) | `0.0 <= motion_min_mean_diff <= 255.0`. Diferencia media mínima entre `t=15s` y `t=50%` (o `t=85%` si el video dura ~30s). |
| `motion_max_psnr` | `float` | No (`42.0`) | `0.0 <= motion_max_psnr <= 100.0`. PSNR máximo permitido para descartar frames congelados. |
| `subtitle_band_top_ratio` | `float` | No (`0.72`) | `0.0 <= subtitle_band_top_ratio <= 0.95`. Límite superior normalizado de la banda inferior de subtítulos. |
| `subtitle_band_bottom_ratio` | `float` | No (`0.98`) | `0.05 <= subtitle_band_bottom_ratio <= 1.0` y `> subtitle_band_top_ratio`. Límite inferior normalizado de la banda de subtítulos. |
| `subtitle_min_contrast_std` | `float` | No (`12.0`) | `0.0 <= subtitle_min_contrast_std <= 128.0`. Contraste mínimo (std) en la banda inferior durante subtítulos activos. |
| `subtitle_min_bright_ratio` | `float` | No (`0.003`) | `0.0 <= subtitle_min_bright_ratio <= 1.0`. Proporción mínima de píxeles brillantes de texto en la banda inferior. |
| `expected_video_codec` | `string` | No (`"h264"`) | No vacía. Codec esperado en `ffprobe` (ej. `"h264"`). |
| `expected_lufs` | `float \| null` | No (`null`) | Si está presente, `-36.0 <= expected_lufs <= 0.0`. Si es `null`, usa `-18.0` en `sleep_history` y `-16.0` en canales estándar. |
| `lufs_tolerance` | `float` | No (`2.0`) | `0.0 < lufs_tolerance <= 12.0`. Tolerancia `± LUFS` respecto a `expected_lufs`. |
| `fps_tolerance` | `float` | No (`1.0`) | `0.0 <= fps_tolerance <= 10.0`. Tolerancia `± FPS` respecto a `visual.fps`. |

### `PackagingConfig`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `thumbnail_template` | `string` | Sí | No vacía. |
| `brand_colors` | `list[string]` | Sí | `min_length = 1`; cada color con patrón hexadecimal `^#[0-9A-Fa-f]{6}$`. |
| `default_tags` | `list[string]` | No (`[]`) | Cada string no vacía. |

---

## 8. `stage_status.json` — `StageStatusDocument`

Estado verificable y persistido atómicamente por etapa dentro de `runs/{job_id}/stage_status.json` para habilitar checkpointing y reanudación selectiva (`--resume-from <script|tts|subtitles|video>`).

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `job_id` | `string` | Sí | No vacía. |
| `channel_id` | `string` | Sí | No vacía. |
| `stages` | `dict[StageName, StageCheckpointEntry]` | No (`{}`) | Mapa indexado por `"script" \| "tts" \| "subtitles" \| "video"`. |
| `updated_at` | `string (ISO-8601 UTC)` | No (UTC actual) | Cadena no vacía validada con `datetime.fromisoformat`. |

### `StageCheckpointEntry`

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `stage` | `"script" \| "tts" \| "subtitles" \| "video"` | Sí | Literal exacto. |
| `status` | `"pending" \| "running" \| "completed" \| "failed" \| "skipped"` | Sí | Literal exacto. |
| `input_hash` | `string` | Sí | Hash SHA-256 hex de los inputs efectivos acotados al alcance de la etapa (en `script`: solo metadatos de canal/modo/idioma/nicho, `source`, `script`, `llm`, campos de guion de `00_job_config.json` y templates de prompt aplicables al modo/idioma; cambios de `tts`/`audio`/`visual`/`packaging` no invalidan `script`). |
| `input_components` | `dict[string, string]` | No (`{}`) | Mapa `{componente: sha256_hex}` de los inputs individuales que componen `input_hash` para reportar diffs explícitos ante checkpoints desactualizados. |
| `output_files` | `list[string]` | No (`[]`) | Rutas relativas dentro de `runs/{job_id}/` de los artefactos producidos por la etapa; cada elemento no vacío. |
| `updated_at` | `string (ISO-8601 UTC)` | No (UTC actual) | Cadena no vacía validada con `datetime.fromisoformat`. |
| `error` | `string \| null` | No (`null`) | Mensaje de error si `status == "failed"`. |

---

## 9. `05_visual_qa.json` — `VideoVisualQAReport`

Resultado de la verificación visual y técnica automática ejecutada al final de `03_video.py` (o vía `python -m src.cli verify-video <mp4>`), acompañada por la grilla 2×2 `runs/{job_id}/contact_sheet.jpg`.

| Campo | Tipo | Requerido | Restricciones |
| --- | --- | --- | --- |
| `video_path` | `string` | Sí | No vacía; ruta del `.mp4` auditado. |
| `channel_id` | `string \| null` | No (`null`) | Si está presente, no vacía. |
| `channel_mode` | `ChannelMode \| null` | No (`null`) | Modo editorial del canal si se conoce. |
| `status` | `"PASS" \| "WARN" \| "FAIL"` | Sí | Estado global agregado de la verificación. |
| `duration_sec` | `float` | Sí | `>= 0.0`. Duración medida vía `ffprobe`. |
| `elapsed_sec` | `float` | Sí | `>= 0.0`. Tiempo total de ejecución de la auditoría (objetivo `< 3.0s`). |
| `sampled_timestamps_sec` | `list[float]` | No (`[]`) | Instantes muestreados para `contact_sheet.jpg` (`t=2s`, `t=15s`, `50%`, `85%`). |
| `contact_sheet_path` | `string \| null` | No (`null`) | Si está presente, no vacía; ruta a `contact_sheet.jpg`. |
| `checks` | `list[VideoVisualQACheck]` | No (`[]`) | Lista de checks (`black_or_empty_frames`, `intro_card`, `motion`, `subtitles`, `technical_integrity`), cada uno con `name`, `status` (`PASS \| WARN \| FAIL`), `summary` y `metrics` (`dict`). |
| `checked_at` | `string (ISO-8601 UTC)` | No (UTC actual) | Fecha/hora de ejecución. |
