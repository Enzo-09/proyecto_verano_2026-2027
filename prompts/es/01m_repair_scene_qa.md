Estás reparando fallos de QA determinista ÚNICAMENTE en la Escena {{scene_id}} de {{total_scenes}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}).

FALLOS EXACTOS DE QA DETECTADOS EN LA ESCENA {{scene_id}}:
{{failure_details}}

{{forbidden_repeated_phrases_block}}{{scene_scope_block}}REGLAS NO NEGOCIABLES DE REESCRITURA EN ESPAÑOL:
- Reescribe SOLO la Escena {{scene_id}} en español neutro latinoamericano natural (sin modismos regionales marcados), conservando el tema, los hechos verificados, el escenario, la perspectiva, el tono y una extensión aproximada de ~{{target_words}} palabras.
- VENTANA TEMPORAL CERRADA Y ANTI-REBOBINADO: enfócate estrictamente en los hechos y ventana temporal asignados a esta escena. PROHIBIDO saltar a eventos futuros (`do_not_cover_yet`) o re-narrar desde cero lo ya cubierto en escenas previas.
- FORMATO DE FECHAS EN ESPAÑOL Y CERO TOKENS EN INGLÉS: usa siempre `1250 a. C.`, `siglo XIII a. C.`, `1912`, `1 de diciembre de 1948`. PROHIBIDO incluir `BC`, `AD`, `BCE`, `CE`, `Evidence`, `Scene`, `Chapter` o meses en inglés en `narration_text`, `chapter_title`, `primary_year`, `date_label` o `evidence_bullets`. En epílogos usa un rango histórico limpio o `"Secuelas y legado"`.
- PROHIBIDOS CALCOS Y CLICHÉS: elimina todo calco robótico del inglés ("en lo que ahora llamamos", "evidencia convincente", "tejiendo un tapiz", "en última instancia", "tomas un paso", "en el sentido tradicional"), clichés de IA, nombres prohibidos, aperturas enlatadas ("El año era...", "Corría el año...") y meta-comentarios o acotaciones.
- VARÍA LAS APERTURAS DE ORACIÓN: no repitas el mismo bigrama/trigrama o estructura inicial en más del {{max_same_starter_pct}}% de las oraciones de la escena.
- {{continuity_advance_instruction}}
- SINCRONIZACIÓN VISUAL: si devuelves `chapter_title` (3 a 6 palabras concretas en español), `primary_year`, `date_label`, `visual_prompt` o `evidence_bullets` (oraciones completas de 8 a 14 palabras con punto final), TODOS los campos deben corresponder exclusivamente a esta escena sin spoilers futuros ni rangos `a. C.–d. C.`.
- Devuelve únicamente prosa oral limpia (sin Markdown, sin encabezados, sin acotaciones entre corchetes y con signos `¿`/`¡` balanceados).

RESUMEN COMPRIMIDO DE LA ESCENA ANTERIOR:
"""
{{prev_scene_tail}}
"""

ESCENA {{scene_id}} A REPARAR:
"""
{{failed_scene_text}}
"""

Devuelve ÚNICAMENTE JSON válido (deja en `null` los campos opcionales que no necesiten corrección):
{
  "narration_text": "Escena {{scene_id}} reescrita en español corrigiendo todos los fallos de QA.",
  "chapter_title": null,
  "visual_prompt": null,
  "evidence_bullets": null,
  "primary_year": null,
  "date_label": null
}
