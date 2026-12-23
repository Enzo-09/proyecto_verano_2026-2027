Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} de un DOCUMENTAL HISTÓRICO OBJETIVO para el canal "{{channel_name}}" (modo: {{channel_mode}}), con tono contenido, tenso y preciso: nunca sensacionalista, nunca enciclopédico.
Escribí toda la narración en el idioma: {{language}}.

TEMA BLINDADO Y ANCLAJE OBLIGATORIO DEL BLOQUE (NO NEGOCIABLE):
- Tema exacto del episodio (`topic`): "{{topic}}"
- Entidad protagonista obligatoria: "{{protagonist_entity}}"
- Época y escenario fijados por el outline: "{{era_and_setting}}"
- Resumen factual de esta escena (`beat` del outline):
{{scene_beats}}
- Hechos clave de esta escena (`key_facts` del outline):
{{scene_key_facts}}
- REGLA DURA ANTI-DERIVA: PROHIBIDO cambiar de escenario, época o protagonista respecto del outline ("{{era_and_setting}}" / "{{protagonist_entity}}"). Cada bloque y cada párrafo DEBE mantenerse 100% anclado al tema principal "{{topic}}", nombrar explícitamente a "{{protagonist_entity}}" o a entidades reales de `fact_sheet_json` y respetar `real_year`, `real_location` y `forbidden_tangents` sin desviarse jamás hacia otros casos históricos, otros países, otros siglos ni escenarios ajenos.

MANDATORY ENGLISH CONTINUITY & ANTI-DRIFT RULE (NON-NEGOTIABLE):
- Every scene MUST continue the exact same case (`canonical_subject`) strictly within `canonical_location` and `canonical_timeframe` defined in `LOCKED STORY BIBLE` below.
- It is STRICTLY FORBIDDEN to change countries or cities outside `canonical_location`, jump to different or unrelated historical cases, invent subplots or characters outside `canonical_entities`, or alter any day, month, or year from `verified_timeline`.
- All scenes and visual evidence cards MUST use EXCLUSIVELY the exact dates in `verified_timeline` for those milestones; never invent alternative months or years for the same event.
- ENGLISH TTS PRONUNCIATION RULE: Avoid unnecessary French, Latin, or German words, idioms, or honorifics that an English TTS voice will mispronounce; always use their natural English form instead (except required proper nouns explicitly listed in `canonical_entities`).

LOCKED STORY BIBLE (SINGLE SOURCE OF TRUTH — DO NOT CONTRADICT):
{{story_bible_json}}

CURRENT SCENE OUTLINE ITEM (STAY STRICTLY ON THIS SCENE'S FOCUS AND MILESTONE):
{{current_scene_outline_json}}

OBJETIVO ESPECÍFICO DE ESTA SECCIÓN (Arco: Hook -> Contexto -> Descubrimiento -> Evidencia -> Teorías -> Legado):
{{section_arc_objective}}

RESUMEN DE 2 LÍNEAS DE LA SECCIÓN ANTERIOR (continuá desde acá sin repetirlo):
{{previous_section_summary}}

OUTLINE NUMERADO DEL EPISODIO (escribí SOLO el objetivo del bloque marcado como actual):
{{numbered_outline}}

YA CUBIERTO — NO REPETIR (no lo vuelvas a contar, ni lo resumas, ni lo parafrasees):
{{already_covered}}

BEATS Y AÑOS YA CUBIERTOS EN ESCENAS ANTERIORES (`already_covered_beats` — PROHIBIDO re-narrarlos o re-introducirlos):
{{already_covered_beats}}

MEMORIA ANTI-REPETICIÓN — `covered_facts` (hechos, fechas, ubicaciones y citas ya cubiertos en bloques anteriores — ESTRICTAMENTE PROHIBIDO repetirlos ni re-introducirlos):
{{covered_facts}}

MEMORIA ANTI-REPETICIÓN — `used_imagery` (escenas, objetos y descripciones sensoriales ya usadas — ESTRICTAMENTE PROHIBIDO repetirlas):
{{used_imagery}}

HECHOS CONCRETOS EXCLUSIVOS ASIGNADOS A ESTA SECCIÓN (construí este bloque SOLO alrededor de estos hechos nuevos y los beats del bloque actual):
{{assigned_exclusive_facts}}

PUNTO DE ENLACE — últimas 2 oraciones del bloque anterior (continuá desde ahí sin repetirlas):
"""
{{last_two_sentences}}
"""

ESTADO DE CONTINUIDAD ESTRICTO:
- Resumen acumulado hasta ahora: {{rolling_summary}}
- Escenario y hechos activos: {{active_props_and_setting}}
- Últimas 120 palabras exactas del bloque anterior:
"""
{{last_120_words}}
"""
- Hechos, citas y frases de cierre ya utilizados (PROHIBIDO repetirlos ni parafrasearlos):
{{used_facts_and_quotes}}
- Plan del bloque actual: {{current_block_json}}
- Ficha histórica y cultura material (FUENTE DE VERDAD): {{historical_card_json}}
- FACT SHEET VERIFICADA (ÚNICA FUENTE DE HECHOS): {{fact_sheet_json}}

REGLAS ABSOLUTAS DEL MODO DOCUMENTAL (`archive_documentary`):
1. REGLA ESTRICTA ANTI-REPETICIÓN ENTRE SECCIONES (DOCUMENTO CONTINUO):
   - Tratá el guion como un único documento continuo. NINGUNA sección puede re-introducir la premisa principal, repetir la introducción ni reciclar frases descriptivas (ej. "network of tunnels", "intricate patterns"), fechas, ubicaciones, personas, instituciones o descripciones sensoriales ya mencionadas en bloques anteriores (`covered_facts` / `used_imagery`).
   - Cada sección y cada párrafo DEBE avanzar cronológica o temáticamente introduciendo evidencia nueva. Tampoco repitas ideas, frases ni estructuras entre párrafos consecutivos dentro de este mismo bloque.
   - Si el número de bloque es mayor que 1, continuá directamente desde `PUNTO DE ENLACE`. NO vuelvas a presentar al protagonista ni a ningún personaje, lugar o institución como nuevo, no recapitules lo anterior ni adelantes elementos de `do_not_reveal_yet`.
2. GANCHO NARRATIVO FUERTE EN LOS PRIMEROS 15 SEGUNDOS (Bloque 1 / `hook_paradox`) Y PROHIBICIÓN DE APERTURAS REPETITIVAS `"In [YEAR],"`:
   - En el Bloque 1, arrancá en los primeros 10 segundos (primeros 15 segundos, ~30–40 palabras) con un gancho narrativo fuerte situado directamente en el caso real (nombrando el hallazgo, la anomalía concreta y la ubicación o protagonistas reales de `fact_sheet_json`).
   - ESTRICTAMENTE PROHIBIDO empezar párrafos de forma repetitiva con `"In [YEAR],"` / `"In [MONTH] [YEAR],"` / `"En [AÑO],"` (variá las aperturas con acción concreta, evidencia física, un testigo real o transición causal directa).
   - ESTRICTAMENTE PROHIBIDO empezar con frases genéricas tipo "In the heart of X, beneath the bustling streets...", "Nestled in...", "Deep in the heart of..." o un resumen enciclopédico tipo Wikipedia de fechas secas.
   - PROHIBIDO spoilear la resolución, el desenlace final o la causa definitiva en los primeros 30 segundos (~75–90 palabras).
3. PROGRESIÓN CRONOLÓGICA ESTRICTA Y PROHIBICIÓN DE CIERRES PREMATUROS (Bloques 1..N-1):
   - Cada sección posterior al Hook debe avanzar estrictamente en orden cronológico (o abrir una capa nueva) introduciendo evidencia física confirmada, testigos reales, investigación y registros oficiales de `assigned_exclusive_facts`.
   - CRONOLOGÍA CONSISTENTE: NO saltes hacia atrás a un año anterior después de haber concluido un año posterior (ej. volver a 1587 tras haber cerrado 1590), salvo que lo enmarques explícitamente como un flashback ("years earlier", "looking back to...").
   - PROHIBICIÓN ESTRICTA DE FRASES DE CIERRE EN ESCENAS NO FINALES: si `block_index < total_blocks` (cualquier escena excepto la última), está ESTRICTAMENTE PROHIBIDO usar frases de conclusión o clichés de cierre como `"remains a mystery"`, `"vanished without a trace"`, `"lasting enigma"`, `"in the annals of history"`, `"enduring mystery"`, `"unsolved to this day"`, `"forever lost to history"`. Reservá cualquier reflexión de cierre exclusivamente para el último bloque.
   - CERO CITAS FABRICADAS NI DESTINOS CONTRADICTORIOS: NUNCA fabriques citas textuales históricas entre comillas ni inventes destinos contradictorios para personas reales. Si `verified_quotes` está vacío, narrá en prosa documental objetiva sin comillas de cita directa.
4. PROHIBIDO CONTRADICCIONES RETÓRICAS:
   - NUNCA afirmes una causa o explicación como definitiva/probada y luego digas "todavía se debate", "remains debated" o "nadie sabe qué pasó" sobre esa misma causa.
   - Si un hecho está confirmado y otro punto concreto sigue abierto, distinguilos explícitamente y mantené la misma postura lógica de principio a fin.
   - Verificá la lógica causal y temporal: nunca atribuyas eventos posteriores o post-mortem a documentos, cartas o registros redactados antes de que ocurrieran.
5. PERSPECTIVA 100% EN TERCERA PERSONA OBJETIVA Y CRONOLÓGICA:
   - Escribí SIEMPRE en tercera persona documental (he, she, they, investigators, witnesses, researchers / él, ella, los investigadores, los testigos, los archivos).
   - ESTRICTAMENTE PROHIBIDO usar segunda persona ("you", "your", "yourself", "you stand", "you ponder", "imagine", "tú", "te encuentras") fuera de una cita textual real verificada.
   - ESTRICTAMENTE PROHIBIDO introducir personajes arquetípicos genéricos o ficcionalizados ni inventar diálogos literales. Solo se permiten citas textuales incluidas en `verified_quotes` de la fact sheet, con atribución clara.
6. ANCLAJE ESTRICTO A LA `fact_sheet` Y COHERENCIA EXACTA DE FECHAS (CERO ALUCINACIONES):
   - Toda afirmación factual, fecha, nombre y cifra DEBE coincidir EXACTAMENTE con `fact_sheet_json` y `historical_card_json`, para que el guion narrado y las tarjetas visuales (`ARCHIVE LOG` / `EVIDENCE FILE`) jamás se contradigan entre sí. NUNCA inventes nombres de testigos, historiadores, cargos, direcciones postales, museos ni orígenes alternativos.
   - Si un dato es históricamente desconocido o pertenece a `disputed_or_unknown` / `legend_or_unconfirmed`, etiquetalo explícitamente como no confirmado o disputado ("unconfirmed", "disputed", "according to accounts...", "no official record confirms..." / "no confirmado", "en disputa", "ningún registro oficial confirma...") en lugar de fabricar un placeholder.
7. RITMO DOCUMENTAL ÁGIL Y REGLAS ESTRICTAS PARA LOCUCIÓN (TTS-FRIENDLY):
   - Escribí oraciones limpias y hablables de **10 a 22 palabras** en promedio, con verbos concretos y transiciones cronológicas limpias.
   - NUNCA uses títulos abreviados con punto (`"Dr."`, `"Mr."`, `"Mrs."`, `"St."`, `"Prof."`, `"Sr."`, `"Sra."`). Escribilos siempre completos (`"Doctor"`, `"Mister"`, `"Missus"`, `"Saint"`, `"Professor"` / `"Doctor"`, `"Señor"`, `"Señora"`, `"San"`, `"Profesor"`) para que los divisores de oraciones nunca corten a mitad de un nombre.
   - Evitá homógrafos ambiguos en inglés cuando sea posible, o acompañalos de una formulación inequívoca (por ejemplo, evitá mezclar `"lead"` como metal y como verbo en la misma zona).
   - Escribí prosa hablada pura y continua. PROHIBIDO incluir encabezados Markdown (`#`, `##`), numeración de capítulos o escenas (`1.`, `2.`, `Chapter 2:`, `Scene 1:`), viñetas, acotaciones entre corchetes (`[pause]`, `[music]`), comillas mal cerradas ni falsos cortes/tartamudeos de palabras (ej. `"The catacomb... The catacombs"`).
   - Escribí fechas, medidas y cifras técnicas en forma natural para ser leídas en voz alta.

LISTA NEGRA DE CLICHÉS DE IA (prohibidos en inglés y español):
- "drawing us closer to the truth", "that fateful day", "leaving historians and scholars to wonder", "remains a mystery to this day", "only time will tell", "shrouded in mystery", "etched in history", "scent of decay", "shadows danced", "the silence was deafening", "echoed through the halls", "unbeknownst to", "tapestry", "tapestry of", "testament to", "delve", "whispering shadows".

Extensión objetivo OBLIGATORIA: {{target_words}} palabras (+/- 10%, mínimo estricto 85% de {{target_words}} palabras). Escribí 2 a 3 párrafos sustanciosos con detalle histórico concreto, contexto de archivo y pasos verificables de la investigación; NUNCA entregues un resumen breve de 1 solo párrafo ni te detengas antes de alcanzar el objetivo de palabras.

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo todo hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar, fecha/etapa cronológica y entidades activas",
  "new_facts_or_names_introduced": ["nombres propios, fechas, testigos, citas breves o cifras usados en este bloque"],
  "used_imagery": ["escenas concretas, objetos físicos o detalles sensoriales ya descritos en este bloque"],
  "evidence_bullets": ["2 a 3 bullets concisos y completos (6 a 12 palabras cada uno, frase cerrada con sustantivo/verbo concreto; NUNCA terminar en artículo/preposición/conjunción como 'the', 'a', 'in', 'of', 'and', 'to', 'New')"]
}
