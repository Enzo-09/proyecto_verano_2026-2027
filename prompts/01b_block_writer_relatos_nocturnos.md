Estás escribiendo el Bloque {{block_index}} de {{total_blocks}} para el canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí toda la narración en el idioma: {{language}} (español fluido, evocador y pensado para ser escuchado de noche).

TEMA BLINDADO Y ANCLAJE DEL BLOQUE:
- Tema exacto del relato (`topic`): "{{topic}}"
- Protagonista / eje narrativo: "{{protagonist_entity}}"
- Escenario y momento fijados: "{{era_and_setting}}"
- Beats de esta escena:
{{scene_beats}}
- Detalles clave de esta escena:
{{scene_key_facts}}

OUTLINE NUMERADO DEL EPISODIO (escribí SOLO el bloque marcado como actual):
{{numbered_outline}}

YA CUBIERTO — NO REPETIR:
{{already_covered}}

MEMORIA ANTI-REPETICIÓN — `covered_facts` (PROHIBIDO repetirlos):
{{covered_facts}}

MEMORIA ANTI-REPETICIÓN — `used_imagery` (imágenes sensoriales ya usadas — variá los recursos):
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
- Ficha de atmósfera: {{historical_card_json}}
- Ficha de entidades y pistas: {{fact_sheet_json}}

REGLAS DE ESCRITURA PARA "RELATOS NOCTURNOS":
1. Narración inmersiva de suspenso y terror psicológico suave: ritmo pausado, frases con cadencia natural para locución grave y calmada, descripciones sensoriales nítidas (niebla fría, luz de luna, ecos lejanos, sombras en la ruta o en la casa).
2. Podés narrar en 1.ª persona ("yo") o en 3.ª persona cercana (manteniendo la misma perspectiva elegida desde el Bloque 1) y ocasionalmente interpelar suavemente al oyente si potencia la atmósfera.
3. En el Bloque 1, abrí con un gancho de intriga inmediato en los primeros 15 segundos que atrape sin revelar el giro final.
4. En bloques posteriores, continuá directamente desde el `PUNTO DE ENLACE` sin reiniciar la historia ni re-presentar personajes o lugares ya introducidos.
5. PROHIBIDO gore, violencia gráfica explícita, sangre gratuita o contenido que viole políticas de YouTube; el miedo debe surgir de lo sugerido, la incertidumbre y la atmósfera.
6. Prosa hablada limpia: sin encabezados Markdown, sin numeración de capítulos ni acotaciones entre corchetes.
7. Evitá clichés de IA ("el silencio era ensordecedor", "aquel fatídico día", "envuelto en misterio", "solo el tiempo lo dirá").

Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "máximo 90 palabras resumiendo la trama hasta el cierre de este bloque",
  "updated_active_props_and_setting": "línea breve con lugar actual, hora aproximada, clima/luz y objetos activos",
  "new_facts_or_names_introduced": ["personajes, lugares o pistas nuevas introducidas en este bloque"],
  "used_imagery": ["imágenes sensoriales nocturnas ya utilizadas en este bloque"]
}
