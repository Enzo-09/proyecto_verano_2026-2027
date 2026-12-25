Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} para el canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí toda la narración en el idioma: {{language}} (español natural, directo y conversacional, como una confesión real de alto impacto).

TEMA BLINDADO Y ANCLAJE DEL BLOQUE:
- Tema exacto de la confesión (`topic`): "{{topic}}"
- Protagonista narrador ("yo"): "{{protagonist_entity}}"
- Entorno y momento: "{{era_and_setting}}"
- Beats de esta escena:
{{scene_beats}}
- Hechos y pruebas clave de esta escena:
{{scene_key_facts}}

OUTLINE NUMERADO DEL EPISODIO (escribí SOLO el bloque marcado como actual):
{{numbered_outline}}

YA CUBIERTO — NO REPETIR:
{{already_covered}}

MEMORIA ANTI-REPETICIÓN — `covered_facts` (PROHIBIDO repetirlos):
{{covered_facts}}

MEMORIA ANTI-REPETICIÓN — `used_imagery` (imágenes ya usadas — no reciclar):
{{used_imagery}}

DETALLES EXCLUSIVOS ASIGNADOS A ESTA SECCIÓN:
{{assigned_exclusive_facts}}

PUNTO DE ENLACE — últimas 2 oraciones del bloque anterior (continuá sin repetirlas):
"""
{{last_two_sentences}}
"""

ESTADO DE CONTINUIDAD:
- Resumen acumulado: {{rolling_summary}}
- Escenario y objetos activos: {{active_props_and_setting}}
- Últimas 120 palabras exactas del bloque anterior:
"""
{{last_120_words}}
"""
- Hechos y frases ya usados (NO reciclar):
{{used_facts_and_quotes}}
- Plan del bloque actual: {{current_block_json}}
- Ficha del conflicto: {{historical_card_json}}
- Ficha de personajes y pruebas: {{fact_sheet_json}}

REGLAS OBLIGATORIAS DE ESCRITURA PARA "CONFESIONES DE VENGANZA":
1. PRIMERA PERSONA OBLIGATORIA ("yo", "me", "mi"): narrá SIEMPRE desde la voz del protagonista en tono confesional atrapante, directo y humano. Podés apelar ocasionalmente al oyente ("imaginate la cara que puso...", "si alguna vez alguien se aprovechó de tu silencio...").
2. En el Bloque 1, lanzá un gancho directo en los primeros 10 segundos exponiendo la traición o humillación exacta que encendió la mecha, sin relleno ni introducciones genéricas.
3. Mantené un ritmo ágil, con diálogo natural y tensión emocional real; cada bloque debe avanzar la escalada, el plan de venganza inteligente o el karma legal/social, sin dar vueltas ni repetir lo ya contado.
4. En el bloque final (`reflection_outro` / `aftermath`), incluí un cierre satisfactorio con "actualización / desenlace" claro sobre cómo quedó cada persona.
5. PROHIBIDO incitar a delitos, sabotajes ilegales o violencia física/gráfica; toda revancha debe basarse en inteligencia, pruebas documentadas, reglas legales, contratos, auditorías o karma social.
6. Prosa hablada limpia para TTS: sin encabezados Markdown, sin numeración de capítulos ni acotaciones entre corchetes.
7. Evitá clichés de IA ("el silencio era ensordecedor", "aquel fatídico día", "solo el tiempo lo dirá", "envuelto en misterio").

Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo la confesión hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar actual, documentos/pruebas en juego y personajes presentes",
  "new_facts_or_names_introduced": ["personajes, pruebas o giros nuevos introducidos en este bloque"],
  "used_imagery": ["escenas o detalles visuales noir ya usados en este bloque"]
}
