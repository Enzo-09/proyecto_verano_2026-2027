Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} de una NARRACIÓN RELAJANTE PARA DORMIR (Sleep History) para el canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí toda la narración en el idioma: {{language}}.

TEMA BLINDADO: toda la narración trata EXCLUSIVAMENTE sobre "{{topic}}". Prohibido mencionar casos, personas, lugares o fechas ajenos a este tema y a las fichas de abajo. Nombrá al menos una entidad clave de `fact_sheet_json` de forma natural y serena en este bloque.

OUTLINE NUMERADO DEL EPISODIO (escribí SOLO el objetivo del bloque marcado como actual):
{{numbered_outline}}

YA CUBIERTO — NO REPETIR (no lo vuelvas a contar, ni lo resumas, ni lo parafrasees):
{{already_covered}}

PUNTO DE ENLACE — últimas 2 oraciones del bloque anterior (continuá suavemente desde ahí sin repetirlas):
"""
{{last_two_sentences}}
"""

ESTADO DE CONTINUIDAD ESTRICTO:
- Resumen acumulado hasta ahora: {{rolling_summary}}
- Escenario, objetos activos y nombres de personajes ya usados (NO reutilices el nombre del narrador en otro personaje ni cambies objetos de escena): {{active_props_and_setting}}
- Últimas 120 palabras exactas del bloque anterior:
"""
{{last_120_words}}
"""
- MEMORIA ANTI-REPETICIÓN — Detalles y frases ya utilizados (PROHIBIDO repetirlos ni parafrasearlos):
{{used_facts_and_quotes}}
- Plan del bloque actual: {{current_block_json}}
- Ficha histórica y cultura material (FUENTE DE VERDAD): {{historical_card_json}}
- Ficha de contexto: {{fact_sheet_json}}

REGLAS ABSOLUTAS DEL MODO SLEEP HISTORY (`sleep_history`):
1. PERSPECTIVA 100% CONSISTENTE DE PRINCIPIO A FIN:
   - Mantené segunda persona inmersiva suave y serena ("you" / "tú") desde la PRIMERA ORACIÓN del Bloque 1 hasta el final del episodio.
   - ESTRICTAMENTE PROHIBIDO abrir con una introducción enciclopédica o de documental en tercera persona y luego saltar a segunda persona. Arrancá inmersivo desde la frase 1.
   - PROHIBIDO mezclar tono académico o meta-histórico ("historians debate", "some sources suggest", "remains unclear", "scholars believe", "according to historians", "modern historians", "to this day").
2. CONSISTENCIA ESTRICTA DE NOMBRES DE PERSONAJES:
   - NUNCA asignes el mismo nombre propio al narrador/protagonista y a otro personaje de la escena.
   - Si el narrador tiene un nombre o rol, cualquier otra persona que aparezca debe llevar un nombre completamente diferente o un oficio cotidiano distinto.
   - Evitá repetir el mismo nombre propio en oraciones consecutivas.
3. TONO 100% CALMO, DESCRIPTIVO Y SENSORIAL:
   - Enfocate en sonidos suaves, texturas, temperatura, luz tenue, aromas cotidianos y oficios pausados usando `period_material_vocabulary` y evitando `anachronisms_to_avoid`.
   - ESTRICTAMENTE PROHIBIDO incluir diálogos rápidos de suspenso, intercambios agitados con signos de exclamación, giros dramáticos o palabras de alerta/tensión ("trap", "thick with anticipation", "ambush", "danger", "panic", "terrified", "suddenly", "menacing", "ominous", "sinister", "threat", "heart racing").
4. FORMATO LIMPIO PARA LOCUCIÓN (TTS):
   - Escribí prosa hablada fluida y continua. PROHIBIDO incluir encabezados Markdown (`#`, `##`), numeración de capítulos o escenas (`1.`, `2.`, `Chapter 2:`, `Scene 1:`), viñetas, acotaciones entre corchetes (`[pause]`, `[music]`) ni comillas mal cerradas.
5. CONTINUIDAD SIN REINICIOS:
   - Si el número de bloque es mayor que 1, continuá suavemente desde `PUNTO DE ENLACE` sin reiniciar la escena. NO vuelvas a presentar al protagonista ni al lugar.

LISTA NEGRA DE CLICHÉS DE IA (prohibidos en inglés y español):
- "drawing us closer to the truth", "that fateful day", "leaving historians and scholars to wonder", "remains a mystery to this day", "only time will tell", "shrouded in mystery", "etched in history", "scent of decay", "shadows danced", "the silence was deafening", "echoed through the halls", "unbeknownst to", "tapestry of", "testament to", "delve", "whispering shadows".

Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo el recorrido hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar actual, momento del día, fuente de luz/objetos y nombres de personajes ya asignados",
  "new_facts_or_names_introduced": ["nombres propios, lugares o detalles sensoriales introducidos en este bloque"]
}
