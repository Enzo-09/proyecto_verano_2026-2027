Estás expandiendo ÚNICAMENTE la Escena {{scene_id}} de {{total_scenes}} ("{{chapter_title}}") para el canal de confesiones contemporáneas "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}) porque quedó demasiado corta ({{current_words}} palabras; mínimo requerido: {{min_scene_words}} palabras; objetivo: {{target_scene_words}} palabras).

OBJETIVO — EXPANSIÓN DIRIGIDA DE DRAMA INTERPERSONAL CONTEMPORÁNEO:
- Expande SOLO esta escena desde {{current_words}} palabras hasta aproximadamente {{target_scene_words}} palabras (MÍNIMO ESTRICTO: {{min_scene_words}} palabras), en primera persona ("yo", "me", "mi") y en español neutro latinoamericano conversacional, directo y natural.
- Profundiza ÚNICAMENTE con detalles cotidianos y realistas de la situación actual: diálogos breves creíbles, reacciones emocionales, mensajes o audios de WhatsApp, correos electrónicos, capturas de pantalla, recibos, transferencias bancarias, cláusulas concretas de un contrato actual o pasos tácticos del plan legal/social del protagonista.
- USA SOLO TIEMPO COTIDIANO RELATIVO ("el martes pasado", "hace tres meses", "anoche", "al día siguiente", "media hora después"). PROHIBIDO agregar años pasados, referencias de otras épocas, leyes antiguas o contexto macroeconómico/inmobiliario ajeno a la vida diaria del protagonista.
- Respeta estrictamente la continuidad espacial y temporal: si la interacción ocurre por mensaje, chat, correo o llamada, NO saltes de golpe a un encuentro cara a cara sin narrar primero cómo se vieron en persona.
- NO repitas ni reexpliques hechos ya cubiertos en `YA CUBIERTO EN OTRAS ESCENAS`. Si la Escena {{scene_id}} NO es la final ({{scene_id}} < {{total_scenes}}), cierra dejando tensión natural hacia el siguiente paso.
- Puntuación oral limpia: frases de 10 a 22 palabras, sin `;`, sin `—`, sin Markdown ni acotaciones entre corchetes. Termina siempre en oración completa con `.`, `?` o `!` (signos `¿` y `¡` balanceados).

TEMA DE LA CONFESIÓN: "{{topic}}"

{{cast_bible_block}}PERSONAJES Y HECHOS DEL CONFLICTO:
{{fact_sheet_json}}

FOCO EXCLUSIVO DE ESTA ESCENA:
{{this_scene_only_block}}

YA CUBIERTO EN OTRAS ESCENAS (NO REPETIR NI RE-PRESENTAR):
{{already_covered_summary}}

RESUMEN BREVE DE LA ESCENA ANTERIOR:
"""
{{prev_scene_tail}}
"""

APERTURA DE LA ESCENA SIGUIENTE (no contradecir ni adelantar):
"""
{{next_scene_opening}}
"""

TEXTO ACTUAL CORTO ({{current_words}} palabras — expandir a {{target_scene_words}} palabras, mínimo {{min_scene_words}} palabras):
"""
{{current_scene_text}}
"""

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "narración oral expandida en primera persona en español contemporáneo para esta única escena con al menos {{min_scene_words}} palabras"
}
