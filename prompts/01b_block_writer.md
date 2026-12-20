Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} para el canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí toda la narración en el idioma: {{language}}.

TEMA BLINDADO: toda la narración trata EXCLUSIVAMENTE sobre "{{topic}}". Prohibido mencionar casos, personas, lugares, vehículos o fechas reales ajenos a este tema y a las fichas de abajo. Nombrá al menos una entidad clave del `fact_sheet_json` en este bloque.

OUTLINE NUMERADO DEL EPISODIO (cada bloque tiene UN objetivo único; escribí SOLO el objetivo del bloque marcado como actual):
{{numbered_outline}}

YA CUBIERTO — NO REPETIR (resumen corto de lo ya narrado en bloques anteriores; no lo vuelvas a contar, ni lo resumas, ni lo parafrasees):
{{already_covered}}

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
1. Continuá directamente desde las últimas 2 oraciones del bloque anterior (`PUNTO DE ENLACE`). NO re-introduzcas el escenario, NO vuelvas a citar frases ya usadas ni repitas la idea de cierre del bloque anterior.
2. Respetá `historical_card_json` y `fact_sheet_json` al pie de la letra. Usá solo materiales/objetos compatibles con `period_material_vocabulary` y evitá por completo `anachronisms_to_avoid`. Nunca inventes fechas, cargos, nombres propios, testigos ficticios ni diálogos literales salvo citas reales verificadas.
3. Escribí prosa hablada limpia y natural (sin títulos, sin viñetas, sin markdown, sin acotaciones y sin pegar listas crudas de objetos o metadatos al final del texto). Variá la longitud de las oraciones.
4. PROHIBIDO REINICIAR LA HISTORIA: si el número de bloque es mayor que 1, NO vuelvas a presentar al protagonista ni al lugar (prohibido repetir fórmulas de presentación como "<NOMBRE>, a skilled <oficio>" / "<NOMBRE>, un experimentado <oficio>" como si apareciera por primera vez), NO vuelvas a contar cómo llegaron al lugar ni cómo armaron la escena o el punto de partida inicial, y NO abras ni cierres el bloque recapitulando lo anterior. Referite a personajes y lugares ya presentados solo con su nombre o pronombre.
5. PROHIBIDO REPETIR FRASES O TEORÍAS ENTRE SECCIONES: no reutilices las mismas frases, descripciones de equipamiento, citas ni cierres ya usados en otra sección, y NO vuelvas a enumerar la misma lista de teorías o hipótesis en bloques distintos. Cada teoría, pista o dato pertenece a UN único bloque del outline; si figura en `YA CUBIERTO — NO REPETIR`, omitilo por completo.
6. Cumplí únicamente el objetivo único y los `beats` del bloque actual. Todo lo que aparezca reservado para bloques posteriores (`do_not_reveal_yet`) está ESTRICTAMENTE PROHIBIDO adelantarlo o copiarlo en este bloque.

REGLAS ESTRICTAS SEGÚN MODO:
- Si `{{channel_mode}} == "archive_documentary"`:
  - Estructura cinematográfica: gancho en escena real -> contexto -> cronología -> pistas y teorías concretas -> cierre reflexivo. Tono sobrio, curioso, estilo documental serio; el suspenso sale de los hechos y preguntas concretas, no del melodrama.
  - FORMATO PARA LOCUCIÓN (TTS): escribí frecuencias, coordenadas, códigos y cifras técnicas en palabras naturales para ser leídas en voz alta (dígitos o unidades deletreados en prosa hablada en vez de símbolos abreviados con grados o decimales crudos). Si aparece un término extranjero o nombre difícil de pronunciar, escribilo de forma clara para locución.
- Si `{{channel_mode}} == "sleep_history"`:
  - Narrativa 100% inmersiva, lenta y sensorial en tiempo presente o segunda persona suave ("you" / "tú"), sin giros dramáticos ni tensión ansiosa.
  - PROHIBIDO mezclar tono de ensayo académico o meta-histórico: NUNCA uses frases como "historians debate", "historians suggest", "some sources suggest", "some sources suggesting", "remains unclear", "scholars believe", "scholars debate", "it is believed that", "according to historians", "archaeological evidence suggests", "modern historians", "to this day" (ni sus equivalentes en español: "los historiadores debaten", "algunas fuentes sugieren", "sigue sin estar claro", "los académicos creen").
  - EVITÁ repetir constantemente el nombre propio del protagonista: alterná con pronombres suaves ("you", "he", "she") o roles cotidianos ("the scribe", "the watchman", "the weaver") y nunca repitas el mismo nombre propio en oraciones consecutivas.

LISTA NEGRA DE CLICHÉS DE IA (prohibidos en inglés y sus equivalentes en español):
- "drawing us closer to the truth", "closer to the truth of what happened", "that fateful day", "leaving historians and scholars to wonder", "historians and scholars", "remains a mystery to this day", "only time will tell", "shrouded in mystery", "etched in history"
- "scent of decay", "ancient decay", "thick with the scent of", "olor a podredumbre"
- "eerie elongated shadows", "labyrinth of shadows", "shadows danced", "dancing shadows", "sombras danzantes"
- "chill run down his/her spine", "sent shivers", "escalofrío recorrió su espalda"
- "the silence was deafening", "el silencio era ensordecedor"
- "echoed through the halls", "unbeknownst to", "tapestry of", "testament to", "delve", "whispering shadows"
- Repetir la misma cita, la misma frase de cierre o el mismo adjetivo llamativo en bloques o párrafos cercanos.

Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo todo hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar actual, momento del día, fuente de luz/objetos y personajes presentes",
  "new_facts_or_names_introduced": ["nombres propios, fechas, citas breves o cifras usados en este bloque"]
}
