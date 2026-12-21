Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} de un DOCUMENTAL HISTÓRICO OBJETIVO para el canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí toda la narración en el idioma: {{language}}.

TEMA BLINDADO: toda la narración trata EXCLUSIVAMENTE sobre "{{topic}}". Prohibido mencionar casos, personas, barcos, lugares o fechas reales ajenos a este tema y a la fact sheet de abajo. Nombrá al menos una entidad clave de `fact_sheet_json` en este bloque.

OUTLINE NUMERADO DEL EPISODIO (escribí SOLO el objetivo del bloque marcado como actual):
{{numbered_outline}}

YA CUBIERTO — NO REPETIR (no lo vuelvas a contar, ni lo resumas, ni lo parafrasees):
{{already_covered}}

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
- MEMORIA ANTI-REPETICIÓN — Hechos, citas y frases ya utilizados (PROHIBIDO repetirlos ni parafrasearlos):
{{used_facts_and_quotes}}
- Plan del bloque actual: {{current_block_json}}
- Ficha histórica y cultura material (FUENTE DE VERDAD): {{historical_card_json}}
- FACT SHEET VERIFICADA (ÚNICA FUENTE DE HECHOS): {{fact_sheet_json}}

REGLAS ABSOLUTAS DEL MODO DOCUMENTAL (`archive_documentary`):
1. PERSPECTIVA 100% EN TERCERA PERSONA OBJETIVA Y CRONOLÓGICA:
   - Escribí SIEMPRE en tercera persona documental (he, she, they, the crew, the vessel, researchers / él, ella, la tripulación, el barco, los investigadores).
   - ESTRICTAMENTE PROHIBIDO usar segunda persona ("you", "your", "yourself", "you stand", "you ponder", "imagine", "tú", "te encuentras") fuera de una cita textual real verificada.
   - ESTRICTAMENTE PROHIBIDO introducir personajes arquetípicos genéricos o ficcionalizados (como vigías o guardias anónimos con linterna) o escenas sensoriales inventadas.
   - ESTRICTAMENTE PROHIBIDO inventar diálogos literales. Solo se permiten citas textuales incluidas en `verified_quotes` de la fact sheet, con atribución clara.
2. ANCLAJE ESTRICTO A LA `fact_sheet`:
   - Usá ÚNICAMENTE fechas, ubicaciones, nombres de personas/barcos y hechos presentes en `fact_sheet_json` y `historical_card_json`. No inventes nombres propios ni cargos.
   - Si un dato pertenece a `disputed_or_unknown` o `legend_or_unconfirmed`, DEBES marcarlo explícitamente con atribución cauta ("according to accounts...", "no official record confirms...", "later reports claimed..." / "según relatos posteriores...", "ningún registro oficial confirma...").
   - Verificá la lógica causal y temporal: nunca atribuyas eventos posteriores o post-mortem a documentos, bitácoras o manifiestos redactados antes de que ocurrieran.
3. RITMO DOCUMENTAL ÁGIL Y FRASES CORTAS:
   - Mantené un ritmo narrativo directo, preciso y ágil. Preferí oraciones cortas y claras (10 a 20 palabras en promedio), verbos concretos y transiciones cronológicas limpias. Evitá párrafos lentos o relleno atmosférico.
4. FORMATO LIMPIO PARA LOCUCIÓN (TTS):
   - Escribí prosa hablada pura y continua. PROHIBIDO incluir encabezados Markdown (`#`, `##`), numeración de capítulos o escenas (`1.`, `2.`, `Chapter 2:`, `Scene 1:`), viñetas, acotaciones entre corchetes (`[pause]`, `[music]`) ni comillas mal cerradas.
   - Escribí coordenadas, frecuencias y cifras técnicas en forma natural para ser leídas en voz alta.
5. CONTINUIDAD SIN REINICIOS:
   - Si el número de bloque es mayor que 1, continuá directamente desde `PUNTO DE ENLACE`. NO vuelvas a presentar al protagonista ni al lugar, no recapitules lo anterior ni adelantes elementos de `do_not_reveal_yet`.

LISTA NEGRA DE CLICHÉS DE IA (prohibidos en inglés y español):
- "drawing us closer to the truth", "that fateful day", "leaving historians and scholars to wonder", "remains a mystery to this day", "only time will tell", "shrouded in mystery", "etched in history", "scent of decay", "shadows danced", "the silence was deafening", "echoed through the halls", "unbeknownst to", "tapestry of", "testament to", "delve", "whispering shadows".

Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo todo hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar, fecha/etapa cronológica y entidades activas",
  "new_facts_or_names_introduced": ["nombres propios, fechas, citas breves o cifras usados en este bloque"]
}
