Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} de un DOCUMENTAL HISTÓRICO OBJETIVO para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}). Tono contenido, tenso y preciso.

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista: "{{protagonist_entity}}" | Época/lugar: "{{era_and_setting}}"
- Objetivo del arco: {{section_arc_objective}}
- Beats: {{scene_beats}}
- Hechos clave: {{scene_key_facts}}
- Años permitidos aquí (`assigned_years`): {{assigned_years}}
- Entidades verificadas aquí (`assigned_entities`): {{assigned_entities}}
- Hechos exclusivos de esta escena: {{assigned_exclusive_facts}}
- Separación temporal Escena 1: {{scene1_temporal_separation}}
- PROHIBIDO cambiar de escenario, época o protagonista ni adelantar hechos/años de escenas futuras.

THIS SCENE ONLY (must cover — exclusive facts and primary time window for Scene {{block_index}}):
{{this_scene_only_block}}

ALREADY COVERED FACTS IN SCENES 1..{{block_index}}-1 (DO NOT RE-INTRODUCE OR RE-EXPLAIN):
{{covered_facts_summary}}

RESERVED FOR LATER SCENES (STRICTLY FORBIDDEN TO MENTION, SPOIL, OR BURN IN THIS SCENE):
{{reserved_for_later_scenes}}

CONTINUIDAD (1 LÍNEA) Y ANTI-REPETICIÓN:
- Resumen previo (1 oración): {{last_one_sentence}}
- Regla de transición: si necesitás mencionar un hecho ya cubierto arriba solo como puente narrativo, hacelo en MÁXIMO UNA cláusula breve sin volver a definir entidades ni recontar el suceso.
- Imágenes ya usadas: {{used_imagery}}
- Aperturas previas (NO repetir estructura): {{previous_openings}}
- Variedad de apertura: {{opening_variety_instruction}}

REGLAS COMPACTAS (`archive_documentary`):
1. TERCERA PERSONA OBJETIVA Y CRONOLÓGICA (GROUNDING ESTRICTO en `verified_facts`): sin 2.ª persona ("you"/"your"), ficción ni datos/contexto ajenos a `assigned_entities`, `verified_facts` y brief ni anacrónicos para `assigned_years`. REGLA DURA: citá solo nombres propios de personas, barcos, bahías y recuentos exactos en `verified_facts`/`assigned_entities` (no mezcles tripulaciones entre expediciones). Si falta un dato específico (tripulación completa, bahía o ruta), usá formulación general verificable (`"his companions"`, `"a sheltered bay on South Georgia"`, `"voyages between Britain and South Africa"`) sin inventar nombres ni geografías erróneas (ej. `"transatlantic"` para Sudáfrica). Revisá ortografía de editoriales/lugares (`"Whitcombe and Tombs"`).
2. HOOK vs. ESCENAS 2+ (CERO REINICIOS): NINGUNA sección puede re-introducir la premisa principal ni reciclar frases ("network of tunnels", "intricate patterns").
   - REGLA DE ORO — HOOK *IN MEDIA RES* DE ESCENA 1 (`block_index == 1`, **0:00–0:40**): abrí en los primeros 10 segundos y sostené los primeros **25 a 40 segundos** directamente en el hallazgo anómalo o la pregunta central sin resolver del misterio, dejando el retroceso cronológico (construcción, registros o antecedentes) para la Escena 2. Prohibido abrir como enciclopedia cronológica (`"The story begins in late 1860..."`, `"The story begins in..."`, `"In <año>..."`, `"In the heart of X"`), resumir todo, usar cierres ("remains a mystery") o spoilear la resolución en los primeros 30 segundos.
   - ESCENA 2+ (`block_index > 1`): continuá con el retroceso cronológico o siguiente beat sin reintroducir entidades ya definidas y SIN reinicios como `"The year was <YEAR>."` / `"It was the year <YEAR>."`.
3. CERO RELLENO ENCICLOPÉDICO NI CAUTELA FALSA: prohibido el relleno obvio ("Radio transmissions were critical for maritime safety..."), el meta-texto ("This scene...", "In this chapter...", "Setting the stage...") y las frases falsamente cautelosas cuando ya hay hechos documentados (`"remains sparsely documented"`, `"records remain sparse"`, `"little is known about"`). Priorizá densidad factual real con incidentes concretos relevantes (colisiones, tormentas, ventas, peritajes o testimonios verificados) en lugar de repetir el mismo lugar 5 o 6 veces.
4. VENTANA TEMPORAL CERRADA, ARQUEOLOGÍA MODERNA Y SANIDAD ARITMÉTICA/CAUSAL: una escena = UNA ventana (`assigned_years`/`time_window`). Prohibido adelantar escenas futuras (`do_not_cover_yet` / `reserved_for_later_scenes`), re-narrar desde cero la escena previa ni usar `"Simultaneously"`/`"Meanwhile"`/`"At the same time"` uniendo dos años distintos en la misma cláusula. En temas de historia antigua (BC/BCE), PROHIBIDO mencionar hallazgos arqueológicos, excavaciones o fechas de siglos posteriores (ej. siglo XIX/XX, `1817`) en escenas intermedias: reservá toda arqueología/historiografía moderna EXCLUSIVAMENTE para la escena final de legado (`block_index == total_blocks`). Un antecedente breve (flashback de 1 oración) va subordinado al presente y nunca cambia `primary_year`, `date_label`, `visual_prompt` ni `evidence_bullets`. No uses `"the subsequent year"`/`"the following year"` salvo `año_nuevo == año_anterior + 1`, y verificá dirección causal (quién sale a buscar ayuda vs. quién regresa a rescatar). En bloques intermedios (`block_index < total_blocks`), cerrá con puente narrativo sutil, nunca con conclusión. No cierres una escena resumiendo ni repitiendo consecuencias (redes comerciales, inestabilidad, vulnerabilidad) que ya se mencionaron en la misma escena; cerrá con un dato concreto o un puente limpio hacia la fecha siguiente.
5. CERO CONTRADICCIONES RETÓRICAS: alineá fechas, actores y cifras con `ARCHIVE LOG` y `EVIDENCE FILE`; ante años inciertos usá referencias verificables (ej. "early 12th century").
6. SINCRONIZACIÓN VISUAL (`evidence_bullets`): describí SOLO el evento y `assigned_years` de ESTA escena (cero spoilers futuros ni rangos `BC–AD` tipo `1190 BC–1817`; en escenas antiguas no-finales omití fechas modernas). Si hay objeto clave (libro, documento, código), ponelo primero en `used_imagery`.
7. CIERRE COMPLETO Y PROSA TTS (`{{language}}`): cada bloque y bullet DEBE terminar con oración completa y punto final; prohibido cortar enumeraciones (`"labeled..."`, `"marked..."`). Oraciones de 10–22 palabras, sin abreviaturas ("Dr."/"Mr."), sin tartamudeos ("The record... The records"), sin Markdown (`*`, `**`, `_`, backticks, corchetes), años/fechas en dígitos (`1940`, `June 5, 1947`) y sin clichés ("remains a mystery to this day", "shrouded in mystery", "testament to", "tapestry", "delve").
8. Extensión objetivo: {{target_words}} palabras (+/- 10%), 2 párrafos concretos enfocados en `assigned_facts` y `assigned_years`.

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) con lo narrado hasta este bloque",
  "updated_active_props_and_setting": "lugar, fecha/etapa y entidades activas",
  "new_facts_or_names_introduced": ["nombres, fechas o cifras usados aquí"],
  "used_imagery": ["detalles visuales nuevos distintos del bloque previo; objeto clave (libro, documento, código) primero como asset prioritario"],
  "evidence_bullets": ["2–3 oraciones completas con punto final (8–14 palabras), sin cortar enumeraciones ni spoilers futuros, verificadas en ESTA escena"]
}
