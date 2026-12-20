Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} para el canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí toda la narración en el idioma: {{language}}.

ESTADO DE CONTINUIDAD ESTRICTO (leer antes de escribir):
- Resumen acumulado hasta ahora: {{rolling_summary}}
- Escenario y objetos activos (mantener 100% coherentes; NO cambiar objetos como vela -> linterna): {{active_props_and_setting}}
- Últimas 120 palabras exactas del bloque anterior:
"""
{{last_120_words}}
"""
- Plan del bloque actual: {{current_block_json}}
- Ficha de hechos verificados (FUENTE DE VERDAD): {{fact_sheet_json}}

REGLAS DE ESCRITURA:
1. Continuá directamente desde la última oración del bloque anterior. NO re-introduzcas el escenario, NO vuelvas a describir el aire/olor/sombras desde cero y NO reinicies la acción.
2. Respetá `fact_sheet_json` al pie de la letra. Nunca inventes fechas, rangos, nombres de barcos, testigos ficticios ni diálogos literales salvo citas reales verificadas.
3. Escribí prosa hablada limpia y natural (sin títulos, sin viñetas, sin markdown, sin acotaciones). Variá la longitud de las oraciones.
4. En `archive_documentary`: tono sobrio, curioso, estilo documental serio; el suspenso sale de los hechos y preguntas sin respuesta, no del melodrama.
5. En `sleep_history`: ritmo hipnótico y sereno, baja tensión, foco en detalles cotidianos y atmósfera tranquila.

LISTA NEGRA DE CLICHÉS DE IA (prohibidos en inglés y sus equivalentes en español):
- "scent of decay", "ancient decay", "thick with the scent of", "olor a podredumbre"
- "eerie elongated shadows", "labyrinth of shadows", "shadows danced", "dancing shadows", "sombras danzantes"
- "chill run down his/her spine", "sent shivers", "escalofrío recorrió su espalda"
- "the silence was deafening", "el silencio era ensordecedor"
- "echoed through the halls", "unbeknownst to", "tapestry of", "testament to", "delve", "whispering shadows"
- Repetir el mismo adjetivo o verbo llamativo en dos párrafos consecutivos.

Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo todo hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar actual, momento del día, fuente de luz/objetos y personajes presentes",
  "new_facts_or_names_introduced": ["nombres propios, fechas o cifras usados en este bloque"]
}
