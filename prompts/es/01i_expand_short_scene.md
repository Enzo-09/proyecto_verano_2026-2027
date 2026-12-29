Estás expandiendo ÚNICAMENTE la Escena {{scene_id}} de {{total_scenes}} ("{{chapter_title}}") para el canal {{channel_mode}} "{{channel_name}}" en español neutro latinoamericano (idioma: {{language}}) porque quedó demasiado corta ({{current_words}} palabras; mínimo requerido: {{min_scene_words}} palabras; objetivo: {{target_scene_words}} palabras).

OBJETIVO — EXPANSIÓN DIRIGIDA SIN RELLENO NI REPETICIÓN:
- Expande SOLO esta escena desde {{current_words}} palabras hasta aproximadamente {{target_scene_words}} palabras (MÍNIMO ESTRICTO: {{min_scene_words}} palabras), en español neutro latinoamericano natural, sin modismos regionales marcados.
- Conserva intactos el foco narrativo y la posición cronológica de la escena, profundizando únicamente con detalles históricos verificables, contexto documental y evidencia física tomados estrictamente de `FACT SHEET` y `STORY BIBLE BLOQUEADA`.
- PROHIBIDO rellenar con texto enciclopédico genérico, preguntas retóricas vacías, melodrama, calcos robóticos del inglés ("en lo que ahora llamamos", "evidencia convincente", "tejiendo un tapiz", "en última instancia", "tomas un paso", "en el sentido tradicional") ni clichés de IA ("en el corazón de", "un silencio ensordecedor", "aquel fatídico día", "solo el tiempo lo dirá").
- Usa SIEMPRE formato de fechas en español (`1250 a. C.`, `siglo XIII a. C.`, `1912`, `1 de diciembre de 1948`). PROHIBIDO filtrar tokens en inglés (`BC`, `AD`, `BCE`, `CE`, `Evidence`, `Scene`, `Chapter`).
- Si la Escena {{scene_id}} NO es la escena final ({{scene_id}} < {{total_scenes}}), cierra con un puente narrativo sobrio hacia el siguiente hito, nunca con resumen conclusivo ni clichés de cierre. Si es Escena 2+, nunca uses aperturas enlatadas ("El año era...", "Corría el año...").
- NO repitas, reintroduzcas ni reexpliques hechos, fechas, testigos o citas ya cubiertos en `YA CUBIERTO EN OTRAS ESCENAS`. Mantén la apertura propia y distinta de esta escena.
- PROHIBIDO inventar testigos, detectives, citas textuales o hechos ausentes del brief. Termina siempre en oración completa con punto (.), `?` o `!` (con signos `¿` y `¡` balanceados), sin Markdown ni acotaciones.

TEMA: "{{topic}}"

STORY BIBLE BLOQUEADA:
{{story_bible_json}}

FACT SHEET VERIFICADA:
{{fact_sheet_json}}

FICHA HISTÓRICA:
{{historical_card_json}}

SOLO ESTA ESCENA (mantente estrictamente dentro de estos hechos y ventana temporal):
{{this_scene_only_block}}

YA CUBIERTO EN OTRAS ESCENAS (NO REINTRODUCIR NI REEXPLICAR):
{{already_covered_summary}}

RESUMEN COMPRIMIDO DE LA ESCENA ANTERIOR (1 oración):
"""
{{prev_scene_tail}}
"""

APERTURA DE LA ESCENA SIGUIENTE (no contradecir ni repetir):
"""
{{next_scene_opening}}
"""

TEXTO ACTUAL CORTO ({{current_words}} palabras — expandir a {{target_scene_words}} palabras, mínimo {{min_scene_words}} palabras):
"""
{{current_scene_text}}
"""

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "narración oral expandida en español para esta única escena con al menos {{min_scene_words}} palabras"
}
