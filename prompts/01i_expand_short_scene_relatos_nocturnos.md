Estás expandiendo ÚNICAMENTE la Escena {{scene_id}} de {{total_scenes}} ("{{chapter_title}}") para el canal "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}) porque quedó demasiado corta ({{current_words}} palabras; mínimo requerido: {{min_scene_words}} palabras; objetivo: {{target_scene_words}} palabras).

OBJETIVO — EXPANSIÓN ATMOSFÉRICA SIN DIGRESIONES ENCICLOPÉDICAS NI REPETICIÓN:
- Expande SOLO esta escena desde {{current_words}} palabras hasta aproximadamente {{target_scene_words}} palabras (MÍNIMO ESTRICTO: {{min_scene_words}} palabras), manteniendo el mismo tiempo verbal, perspectiva y registro léxico/regional del relato.
- Profundiza EXCLUSIVAMENTE con detalles sensoriales nocturnos inmediatos (sonidos en la oscuridad, sombras, frío, respiración, intuición del protagonista, pequeños indicios de inquietud) y avance de la tensión psicológica.
- ESTRICTAMENTE PROHIBIDO rellenar con trivia histórica, colonial, geográfica o zoológica ("siglo XVI", "época colonial", "abundante en la región", "fauna local", datos enciclopédicos o explicaciones didácticas).
- PROHIBIDO repetir eventos ya ocurridos en escenas anteriores, cambiar horas/anclas internas o usar clichés de terror/IA ("el aire era denso", "un silencio ensordecedor", "como ojos vacíos", "espectros silenciosos", "silencio casi palpable", "cala los huesos") o errores gramaticales ("durante de", "me devolvía al reflejo").
- Termina siempre en oración completa con punto (.), `?` o `!` (con signos `¿` y `¡` balanceados), sin Markdown ni acotaciones.

TEMA: "{{topic}}"

FICHA DE ATMÓSFERA Y ESCENARIO:
{{historical_card_json}}

YA CUBIERTO EN OTRAS ESCENAS (NO REPETIR):
{{already_covered_summary}}

CIERRE DE LA ESCENA ANTERIOR:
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
  "narration_text": "narración nocturna expandida en español para esta única escena con al menos {{min_scene_words}} palabras"
}
