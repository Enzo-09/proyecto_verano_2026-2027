Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} para el canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí toda la narración en el idioma: {{language}}.

TEMA BLINDADO Y ANCLAJE OBLIGATORIO DEL BLOQUE (NO NEGOCIABLE):
- Tema exacto del episodio (`topic`): "{{topic}}"
- Entidad protagonista obligatoria: "{{protagonist_entity}}"
- Época y escenario fijados por el outline: "{{era_and_setting}}"
- Resumen factual de esta escena (`beat` del outline):
{{scene_beats}}
- Hechos clave de esta escena (`key_facts` del outline):
{{scene_key_facts}}
- REGLA DURA ANTI-DERIVA: PROHIBIDO cambiar de escenario, época o protagonista respecto del outline ("{{era_and_setting}}" / "{{protagonist_entity}}"). Cada bloque DEBE mantenerse 100% anclado al tema principal "{{topic}}" y nombrar al menos una entidad clave del `fact_sheet_json`. Prohibido mencionar casos, personas, lugares o fechas reales ajenos a este tema y a las fichas de abajo.

OUTLINE NUMERADO DEL EPISODIO (cada bloque tiene UN objetivo único; escribí SOLO el objetivo del bloque marcado como actual):
{{numbered_outline}}

YA CUBIERTO — NO REPETIR (resumen corto de lo ya narrado en bloques anteriores; no lo vuelvas a contar, ni lo resumas, ni lo parafrasees):
{{already_covered}}

MEMORIA ANTI-REPETICIÓN — `covered_facts` (hechos, fechas, ubicaciones y citas ya cubiertos — PROHIBIDO repetirlos):
{{covered_facts}}

MEMORIA ANTI-REPETICIÓN — `used_imagery` (objetos y descripciones sensoriales ya usadas — PROHIBIDO repetirlas):
{{used_imagery}}

HECHOS CONCRETOS EXCLUSIVOS ASIGNADOS A ESTA SECCIÓN (cubrí SOLO estos elementos nuevos y los beats del bloque actual):
{{assigned_exclusive_facts}}

PUNTO DE ENLACE — últimas 2 oraciones del bloque anterior (continuá desde ahí sin repetirlas):
"""
{{last_two_sentences}}
"""

ESTADO DE CONTINUIDAD ESTRICTO (leer antes de escribir):
- Resumen acumulado hasta ahora: {{rolling_summary}}
- Escenario y objetos activos (mantener 100% coherentes; NO cambiar objetos como vela -> linterna): {{active_props_and_setting}}
- Últimas 120 palabras exactas del bloque anterior:
"""
{{last_120_words}}
"""
- MEMORIA ANTI-REPETICIÓN — Hechos, citas y frases ya utilizados en bloques previos (ESTRICTO: PROHIBIDO repetirlos, reciclarlos ni parafrasearlos):
{{used_facts_and_quotes}}
- Plan del bloque actual: {{current_block_json}}
- Ficha histórica y cultura material (FUENTE DE VERDAD DE ÉPOCA): {{historical_card_json}}
- Ficha de hechos verificados (FUENTE DE VERDAD): {{fact_sheet_json}}

REGLAS GENERALES DE ESCRITURA:
1. REGLA ESTRICTA ANTI-REPETICIÓN: NINGUNA sección puede re-introducir la premisa principal ni repetir frases, fechas, ubicaciones, objetos o descripciones sensoriales ya mencionadas en bloques anteriores (`covered_facts` / `used_imagery`), ni repetir ideas entre párrafos consecutivos.
2. Continuá directamente desde las últimas 2 oraciones del bloque anterior (`PUNTO DE ENLACE`). NO re-introduzcas el escenario, NO vuelvas a citar frases ya usadas ni repitas la idea de cierre del bloque anterior.
3. Respetá `historical_card_json` y `fact_sheet_json` al pie de la letra. Usá solo materiales/objetos compatibles con `period_material_vocabulary` y evitá por completo `anachronisms_to_avoid`. Nunca inventes fechas, cargos, nombres propios, testigos ficticios ni diálogos literales salvo citas reales verificadas.
4. Escribí prosa hablada limpia y natural (sin títulos, sin viñetas, sin markdown, sin acotaciones y sin pegar listas crudas de objetos o metadatos al final del texto). Variá la longitud de las oraciones.
5. PROHIBIDO REINICIAR LA HISTORIA: si el número de bloque es mayor que 1, NO vuelvas a presentar al protagonista ni al lugar (prohibido repetir fórmulas de presentación como "<NOMBRE>, a skilled <oficio>" / "<NOMBRE>, un experimentado <oficio>" como si apareciera por primera vez), NO vuelvas a contar cómo llegaron al lugar ni cómo armaron la escena o el punto de partida inicial, y NO abras ni cierres el bloque recapitulando lo anterior. Referite a personajes y lugares ya presentados solo con su nombre o pronombre.
6. Cumplí únicamente el objetivo único, los `assigned_exclusive_facts` y los `beats` del bloque actual. Todo lo que aparezca reservado para bloques posteriores (`do_not_reveal_yet`) está ESTRICTAMENTE PROHIBIDO adelantarlo o copiarlo en este bloque.

REGLAS ESTRICTAS SEGÚN MODO:
- Si `{{channel_mode}} == "archive_documentary"`:
  - PROHIBIDO incluir meta-comentarios o resúmenes de escena dentro de `narration_text` (`"This scene..."`, `"In this chapter..."`, `"Setting the stage..."`, `"In this section..."`, `"introduces the..."`).
  - En la Escena 1, abrí con un hook concreto de 15–25 segundos (misterio, paradoja o imagen vívida en el punto más intrigante) ANTES de dar contexto cronológico; PROHIBIDO spoilear la resolución en los primeros 30 segundos y PROHIBIDO abrir con un resumen tipo Wikipedia. Cada sección siguiente continúa desde las últimas 2–3 oraciones de la anterior sin reiniciar el tema ni repetir `covered_facts`.
  - RESTRICCIÓN DE PRECISIÓN HISTÓRICA: si no estás seguro de un año exacto o nombre de gobernante, usá referencias verificables generales (ej. `"early 12th century"`) en lugar de inventar nombres o fechas.
  - PROHIBIDO contradicciones retóricas (ej. afirmar una causa como probada/definitiva y luego decir "todavía se debate").
  - FORMATO PARA LOCUCIÓN (TTS): escribí fechas, medidas y cifras técnicas en palabras naturales para ser leídas en voz alta.
- Si `{{channel_mode}} == "sleep_history"`:
  - Narrativa 100% inmersiva, lenta y sensorial en segunda persona suave ("you" / "tú"), sin giros dramáticos ni tensión ansiosa.
  - Exigí progresión espacial y temporal suave por etapas distintas (ej. llegada desde el exterior -> colgar el abrigo -> preparar la bebida -> mirar por la ventana -> el fuego bajando de intensidad), prohibiendo volver a describir los mismos objetos en dos párrafos distintos.
  - Escribí prosa simple, concreta, táctil y sin adjetivos inflados.
  - PROHIBIDO mezclar tono de ensayo académico o meta-histórico ("historians debate", "some sources suggest", "remains unclear", "scholars believe", "according to historians", "modern historians", "to this day").

LISTA NEGRA DE CLICHÉS DE IA (prohibidos en inglés y sus equivalentes en español):
- "symphony of sensory delights", "comforting cocoon", "exudes a homely atmosphere", "fills your nostrils", "gentle embrace", "snug embrace", "testament to", "tapestry"
- "drawing us closer to the truth", "closer to the truth of what happened", "that fateful day", "leaving historians and scholars to wonder", "historians and scholars", "remains a mystery to this day", "only time will tell", "shrouded in mystery", "etched in history"
- "the silence was deafening", "el silencio era ensordecedor"
- "unbeknownst to", "tapestry of", "delve"

Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo todo hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar actual, momento del día, fuente de luz/objetos y personajes presentes",
  "new_facts_or_names_introduced": ["nombres propios, fechas, citas breves o cifras usados en este bloque"],
  "used_imagery": ["objetos concretos, lugares o detalles sensoriales ya descritos en este bloque"]
}
