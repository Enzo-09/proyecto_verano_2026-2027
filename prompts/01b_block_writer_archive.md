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

ALREADY COVERED IN SCENES 1..{{block_index}}-1 (DO NOT RE-INTRODUCE OR RE-EXPLAIN):
{{covered_facts_summary}}

CONTINUIDAD (1 LÍNEA) Y ANTI-REPETICIÓN:
- Resumen previo (1 oración): {{last_one_sentence}}
- Regla de transición: si necesitás mencionar un hecho ya cubierto arriba solo como puente narrativo, hacelo en MÁXIMO UNA cláusula breve sin volver a definir entidades ni recontar el suceso.
- Imágenes ya usadas: {{used_imagery}}
- Aperturas previas (NO repetir estructura): {{previous_openings}}
- Variedad de apertura: {{opening_variety_instruction}}

REGLAS COMPACTAS (`archive_documentary`):
1. TERCERA PERSONA OBJETIVA Y CRONOLÓGICA (GROUNDING ESTRICTO): prohibido usar segunda persona ("you"/"your"), ficcionalizar, inventar citas o introducir nombres, cargos, empleadores, instituciones o contexto geopolítico ausentes de `assigned_entities` y del brief verificado (`FACT PACK`/`FACT SHEET`). Si un dato contextual (empleador, organismo oficial, alianza o guerra) no figura en las fuentes del brief, NO lo inventes ni lo infieras por tu cuenta. Jamás mezcles instituciones o conflictos anacrónicos respecto de `assigned_years`.
2. CONTRATO ESTRICTO DE ALCANCE HOOK vs. ESCENAS 2+ (CERO REINICIOS): NINGUNA sección puede re-introducir la premisa principal ni reciclar frases ("network of tunnels", "intricate patterns").
   - REGLA DE ORO — HOOK DE ESCENA 1 (`block_index == 1`, **Hook 0:00–0:45**): abrí en los primeros 10 segundos con un hook concreto de 15 a 25 segundos directo en la escena más intrigante o el núcleo humano/misterioso del caso (la transmisión, la anomalía concreta y la pregunta central que sostiene el video), SIN explicar todavía la historiografía de periódicos, publicaciones ni la cronología editorial. Prohibido resumir la historia completa, abrir tipo Wikipedia o con `"In the heart of X, beneath the bustling streets"` o `"In <año>..."`, usar frases de cierre ("remains a mystery", "in conclusion") o spoilear el desenlace en los primeros 30 segundos.
   - Si `block_index > 1` (**Escena 2 en adelante**): retomá exactamente desde donde terminó el bloque anterior sin reiniciar la premisa, sin reintroducir entidades/personas/diarios ya definidos en el Hook y SIN aperturas enlatadas de reinicio como `"The year was <YEAR>."` / `"It was the year <YEAR>."` (especialmente si ya se avanzó a un año posterior).
3. CERO RELLENO ENCICLOPÉDICO GENÉRICO: prohibido escribir párrafos obvios de manual (ej. "Radio transmissions were critical for maritime safety...", "The timing is significant, Europe was embroiled in World War II...", "At the time, X played a crucial role in...") que no aporten un dato concreto a la investigación. Priorizá hechos específicos, pistas documentadas, contradicciones físicas/de archivo y preguntas abiertas que sostengan la retención. Prohibido meta-texto ("This scene...", "In this chapter...", "Setting the stage...") y frases recicladas ("network of tunnels", "intricate patterns").
4. DISCIPLINA CRONOLÓGICA INTRA-ESCENA: mantenete estrictamente enfocado en la ventana temporal asignada en `THIS SCENE ONLY` (`assigned_years`) sin saltar caóticamente entre 3–4 décadas dentro de un mismo párrafo o escena no final (solo la escena final de cierre/legado puede sintetizar el arco completo). PROHIBIDO usar conectores de simultaneidad (`"Simultaneously"`, `"At the same time"`, `"Al mismo tiempo"`) para unir eventos ocurridos en años distintos. En bloques intermedios (`block_index < total_blocks`), cerrá con puente narrativo sutil, nunca con conclusión.
5. CERO CONTRADICCIONES RETÓRICAS ni alucinaciones: mantené fechas, actores y cifras alineadas con `ARCHIVE LOG` y `EVIDENCE FILE`; si un año exacto no está confirmado, usá referencias verificables (ej. "early 12th century") o etiquetalo como no confirmado.
6. `evidence_bullets` CON GROUNDING ESTRICTO: cada bullet de `evidence_bullets` DEBE derivarse 100% de hechos verificados del brief asignados a ESTA escena (fechas, lugares, actores e instituciones explícitos en `assigned_facts`/`assigned_entities`, consistentes con `assigned_years`). PROHIBIDO agregar en los bullets contexto geopolítico, patrullas militares, empleadores o instituciones no presentes en el brief o anacrónicos para la fecha de la tarjeta.
7. Prosa hablada limpia para TTS en `{{language}}` (oraciones de 10–22 palabras, sin abreviaturas con punto como "Dr."/"Mr.", sin tartamudeos como "The record... The records", PROHIBIDO usar formato Markdown como `*itálica*`, `**negrita**`, `_subrayado_`, backticks o corchetes; escribí SIEMPRE los años y fechas en dígitos normales como `1940` o `June 5, 1947`, NUNCA deletreados en palabras como `nineteen forty`). Evitá clichés ("remains a mystery to this day", "shrouded in mystery", "testament to", "tapestry", "delve").
8. Extensión objetivo: {{target_words}} palabras (+/- 10%), 2 párrafos concretos enfocados en `assigned_facts` y `assigned_years`.

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) con lo narrado hasta este bloque",
  "updated_active_props_and_setting": "lugar, fecha/etapa y entidades activas",
  "new_facts_or_names_introduced": ["nombres, fechas o cifras usados aquí"],
  "used_imagery": ["objetos o detalles concretos usados aquí"],
  "evidence_bullets": ["2 a 3 oraciones completas, autosuficientes y 100% verificadas en el brief de ESTA escena (8–14 palabras cada una; cero instituciones/guerras/fechas inventadas o anacrónicas)"]
}
