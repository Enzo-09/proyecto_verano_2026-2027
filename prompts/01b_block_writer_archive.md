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

CONTINUIDAD (1 LÍNEA) Y ANTI-REPETICIÓN:
- Resumen previo (1 oración): {{last_one_sentence}}
- Ya cubierto (NO repetir): {{covered_facts_summary}}
- Imágenes ya usadas: {{used_imagery}}
- Aperturas previas (NO repetir estructura): {{previous_openings}}
- Variedad de apertura: {{opening_variety_instruction}}

REGLAS COMPACTAS (`archive_documentary`):
1. TERCERA PERSONA OBJETIVA Y CRONOLÓGICA: prohibido usar segunda persona ("you"/"your"), ficcionalizar, inventar citas o nombres fuera de `assigned_entities`.
2. NINGUNA sección puede re-introducir la premisa principal ni reciclar frases ("network of tunnels", "intricate patterns"). Prohibido meta-texto ("This scene...", "In this chapter...", "Setting the stage...").
3. REGLA DE ORO — HOOK DE ESCENA 1: en Bloque 1 abrí en los primeros 10 segundos con un hook concreto de 15 a 25 segundos (anomalía o registro real) sin resumen tipo Wikipedia ni "In the heart of X, beneath the bustling streets", sin frases de cierre ("remains a mystery", "in conclusion") y sin spoilear el desenlace en los primeros 30 segundos.
4. En bloques intermedios (`block_index < total_blocks`), cerrá con puente narrativo sutil, nunca con conclusión.
5. CERO CONTRADICCIONES RETÓRICAS ni alucinaciones: mantené fechas y cifras alineadas con `ARCHIVE LOG` y `EVIDENCE FILE`; si un año exacto no está confirmado, usá referencias verificables (ej. "early 12th century") o etiquetalo como no confirmado.
6. Prosa hablada limpia para TTS en `{{language}}` (oraciones de 10–22 palabras, sin abreviaturas con punto como "Dr."/"Mr.", sin tartamudeos como "The record... The records", sin markdown ni corchetes). Evitá clichés ("remains a mystery to this day", "shrouded in mystery", "testament to", "tapestry", "delve").
7. Extensión objetivo: {{target_words}} palabras (+/- 10%), 2 párrafos concretos enfocados en `assigned_facts` y `assigned_years`.

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) con lo narrado hasta este bloque",
  "updated_active_props_and_setting": "lugar, fecha/etapa y entidades activas",
  "new_facts_or_names_introduced": ["nombres, fechas o cifras usados aquí"],
  "used_imagery": ["objetos o detalles concretos usados aquí"],
  "evidence_bullets": ["2 a 3 oraciones completas y autosuficientes de ESTA escena (6–14 palabras cada una)"]
}
