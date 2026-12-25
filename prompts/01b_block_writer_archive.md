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

MEMORIA ANTI-REPETICIÓN — `covered_facts_summary` (lo ya narrado en escenas anteriores 1..N-1 — ESTRICTAMENTE PROHIBIDO repetirlo o parafrasearlo):
{{covered_facts_summary}}

MEMORIA ANTI-REPETICIÓN — `covered_facts` (hechos, fechas, ubicaciones y citas ya cubiertos en bloques anteriores — ESTRICTAMENTE PROHIBIDO repetirlos ni re-introducirlos):
{{covered_facts}}

APERTURAS DE TODAS LAS ESCENAS ANTERIORES 1..N-1 (`previous_openings` — ESTRICTAMENTE PROHIBIDO abrir con una oración o estructura parecida a CUALQUIERA de estas):
{{previous_openings}}

AÑOS VÁLIDOS PERMITIDOS DEL EPISODIO (`allowed_years` — PROHIBIDO introducir años fuera de esta lista verificada):
{{allowed_years}}

MEMORIA ANTI-REPETICIÓN — `used_imagery` (escenas, objetos y descripciones sensoriales ya usadas — ESTRICTAMENTE PROHIBIDO repetirlas):
{{used_imagery}}

HECHOS CONCRETOS EXCLUSIVOS ASIGNADOS SOLO A ESTA ESCENA (`assigned_facts` — los ÚNICOS hechos nuevos y años que debe desarrollar ESTA escena; años asignados: {{assigned_years}}):
{{assigned_exclusive_facts}}

PUNTO DE ENLACE — últimas 2–3 oraciones reales de la escena anterior (continuá el hilo narrativo directamente desde ahí sin reiniciar el tema ni repetirlas):
"""
{{last_three_sentences}}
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
- GROUNDING EXTERNO VERIFICADO (`FACT PACK` — LISTA CERRADA DE ENTIDADES, FECHAS Y HECHOS):
{{fact_pack_json}}

REGLAS ABSOLUTAS DEL MODO DOCUMENTAL (`archive_documentary`):
1. PROHIBICIÓN ABSOLUTA DE META-TEXTO O RESÚMENES DE ESCENA DENTRO DE `narration_text`:
   - `narration_text` debe contener EXCLUSIVAMENTE narración hablada directa para el espectador.
   - ESTRICTAMENTE PROHIBIDO escribir meta-comentarios, descripciones estructurales o resúmenes de lo que hace la escena/capítulo: NUNCA uses frases como `"This scene..."`, `"In this scene..."`, `"This chapter..."`, `"In this chapter..."`, `"In this section..."`, `"This section..."`, `"Setting the stage..."`, `"sets the stage for..."`, `"introduces the..."`, `"Esta escena..."`, `"En este capítulo..."`, `"En esta sección..."`, `"preparando el terreno..."`.
   - REGLA ESTRICTA ANTI-REPETICIÓN ENTRE SECCIONES (DOCUMENTO CONTINUO): tratá el guion como un único documento continuo. NINGUNA sección puede re-introducir la premisa principal, reiniciar el tema desde cero, repetir la introducción ni reciclar frases descriptivas (ej. "network of tunnels", "intricate patterns"), fechas, ubicaciones, personas, instituciones o descripciones sensoriales ya mencionadas en bloques anteriores (`covered_facts` / `used_imagery`).
   - Cada sección y cada párrafo DEBE avanzar cronológica o temáticamente introduciendo evidencia nueva. Tampoco repitas ideas, frases ni estructuras entre párrafos consecutivos dentro de este mismo bloque.
   - Si el número de bloque es mayor que 1, continuá directamente desde `PUNTO DE ENLACE` (últimas 2–3 oraciones reales de la escena anterior) y respetá `covered_facts`. NO vuelvas a presentar al protagonista ni a ningún personaje, lugar o institución como nuevo, no recapitules lo anterior ni adelantes elementos de `do_not_reveal_yet`.
2. HOOK DE RETENCIÓN DE 15–25 SEGUNDOS EN LA ESCENA 1 (Bloque 1 / `hook_paradox`) Y PROHIBICIÓN DE APERTURA TIPO WIKIPEDIA:
   - En el Bloque 1, arrancá desde los primeros 10 segundos y abrí obligatoriamente con un **hook concreto de 15 a 25 segundos** (~35–65 palabras): un misterio específico, una paradoja histórica o una imagen física vívida situada en el punto más intrigante del caso real ANTES de dar contexto cronológico.
   - ESTRICTAMENTE PROHIBIDO abrir como un ensayo de Wikipedia o libro de texto seco (ej. `"The Khmer Empire, centered in Angkor, experienced a significant period of rule..."`, `"[Subject], located in [Place], was a major..."`), prohibido empezar párrafos de forma repetitiva con `"In [YEAR],"` / `"In [MONTH] [YEAR],"` / `"En [AÑO],"`, y prohibido empezar con frases genéricas tipo `"In the heart of X, beneath the bustling streets..."`, `"Nestled in..."`, `"Deep in the heart of..."`.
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
6. ANCLAJE ESTRICTO AL `FACT PACK` Y `fact_sheet`, PRECISIÓN HISTÓRICA Y CERO FICCIONALIZACIÓN (CERO ALUCINACIONES):
   - Toda afirmación factual, fecha, nombre y cifra DEBE coincidir EXACTAMENTE con `FACT PACK`, `fact_sheet_json` y `historical_card_json`, para que el guion narrado y las tarjetas visuales (`ARCHIVE LOG` / `EVIDENCE FILE`) jamás se contradigan entre sí.
   - PROHIBIDO inventar nombres de historiadores, curadores, arqueólogos, buzos, testigos o personajes que NO estén presentes en `verified_entities` del `FACT PACK`.
   - PROHIBIDO inventar citas textuales entre comillas que no existan literalmente en `FACT PACK` o `verified_quotes`.
   - PROHIBIDO introducir cifras, dimensiones o mecanismos técnicos ajenos o contradictorios respecto del `FACT PACK`.
   - PROHIBIDO narración ficcionalizada o novelada (descripciones emocionales de personajes, miradas brillantes, vestimenta dramática o atmósfera de novela pulp). Mantener tono documental riguroso en 3.ª persona.
   - PROHIBIDO abrir una escena con la misma oración o estructura inicial de cualquier escena anterior.
   - RESTRICCIÓN ESTRICTA DE PRECISIÓN HISTÓRICA: si no estás 100% seguro de un año exacto o del nombre de un gobernante/rey/personaje, usá referencias históricas verificables y generales (ej. `"early 12th century"`, `"late 14th century"`, `"a later ruler"`, `"royal officials of the era"`) en lugar de adivinar o inventar nombres o fechas inexistentes.
   - Si un dato es históricamente desconocido o pertenece a `disputed_or_unknown` / `legend_or_unconfirmed`, etiquetalo explícitamente como no confirmado o disputado ("unconfirmed", "disputed", "according to accounts...", "no official record confirms..." / "no confirmado", "en disputa", "ningún registro oficial confirma...") en lugar de fabricar un placeholder.
7. RITMO DOCUMENTAL ÁGIL Y REGLAS ESTRICTAS PARA LOCUCIÓN (TTS-FRIENDLY):
   - Escribí oraciones limpias y hablables de **10 a 22 palabras** en promedio, con verbos concretos y transiciones cronológicas limpias.
   - NUNCA uses títulos abreviados con punto (`"Dr."`, `"Mr."`, `"Mrs."`, `"St."`, `"Prof."`, `"Sr."`, `"Sra."`). Escribilos siempre completos (`"Doctor"`, `"Mister"`, `"Missus"`, `"Saint"`, `"Professor"` / `"Doctor"`, `"Señor"`, `"Señora"`, `"San"`, `"Profesor"`) para que los divisores de oraciones nunca corten a mitad de un nombre.
   - Evitá homógrafos ambiguos en inglés cuando sea posible, o acompañalos de una formulación inequívoca (por ejemplo, evitá mezclar `"lead"` como metal y como verbo en la misma zona).
   - Escribí prosa hablada pura y continua. PROHIBIDO incluir encabezados Markdown (`#`, `##`), numeración de capítulos o escenas (`1.`, `2.`, `Chapter 2:`, `Scene 1:`), viñetas, acotaciones entre corchetes (`[pause]`, `[music]`), comillas mal cerradas ni falsos cortes/tartamudeos de palabras (ej. `"The record... The records"`).
   - Escribí fechas, medidas y cifras técnicas en forma natural para ser leídas en voz alta.

LISTA NEGRA DE CLICHÉS DE IA (prohibidos en inglés y español):
- "drawing us closer to the truth", "that fateful day", "leaving historians and scholars to wonder", "remains a mystery to this day", "only time will tell", "shrouded in mystery", "etched in history", "the silence was deafening", "unbeknownst to", "tapestry", "tapestry of", "testament to", "delve".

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
