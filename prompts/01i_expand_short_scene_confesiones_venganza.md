Amplía ÚNICAMENTE la Escena {{scene_id}} de {{total_scenes}} ("{{chapter_title}}") de "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}). Tiene {{current_words}} palabras y necesita {{target_scene_words}} (mínimo {{min_scene_words}}).

CÓMO AMPLIAR:
- Agrega momentos DENTRO de esta escena: réplicas, reacciones y detalles concretos (un recibo, un monto, un mensaje de WhatsApp). No agregues hechos que cambien la historia ni rellenes con clima, olores, paisajes o recuerdos familiares.
- Conserva todo el diálogo existente y convierte los resúmenes en réplicas entre comillas dobles (`"..."`) con hablante claro.
- SEGUNDA VOZ: conserva cada `[VOZ_FEMENINA]` pegado a su réplica y agrégalo antes de la comilla de apertura en las réplicas nuevas dichas por una mujer que no sea quien narra. Nunca en otras.
[[ACTOS_2_3]]
- DIÁLOGO DIRECTO: al terminar debe haber unas {{scene_dialogue_lines}} réplicas entre las dos partes, cerca del {{scene_dialogue_pct}}% de las palabras. Nada de "me dijo que...".
- No cuentes todavía la ejecución del plan ni sus consecuencias.
[[/ACTOS_2_3]]
[[ACTO_4]]
- ACTUALIZACIONES: esta es la ÚNICA escena con actualizaciones. Conserva y amplía los dos párrafos que empiezan literalmente con `Actualización:` y `Segunda actualización, tres meses después:`. Si falta alguno, escríbelo.
- DIÁLOGO DIRECTO: unas {{scene_dialogue_lines}} réplicas en total, cerca del {{scene_dialogue_pct}}% de las palabras.
[[/ACTO_4]]
[[APERTURA]]
- Amplía solo el detonante. PROHIBIDO revelar la venganza, sus consecuencias o cómo estás hoy.
[[/APERTURA]]
[[NO_ACTO_4]]
- SIN ACTUALIZACIONES: ningún párrafo empieza con "Actualización" ni "Segunda actualización"; van únicamente en la Escena {{act4_scene_id}}.
[[/NO_ACTO_4]]

DIRECTIVA OBLIGATORIA DE ESPAÑOL ORAL NATURAL: primera persona, español latino neutro ("computadora", "auto", "celular"), crudo y directo como un post real de Reddit, sin metáforas de novela. El tiempo solo avanza: nunca un "martes pasado" después de "al día siguiente". Sin años ni datos históricos. Sin `;`, `—`, paréntesis, emojis, barras, Markdown ni abreviaturas. Termina en oración completa.

{{cast_bible_block}}TEMA: "{{topic}}"

HECHOS DEL CONFLICTO:
{{fact_sheet_json}}

FOCO DE ESTA ESCENA:
{{this_scene_only_block}}

YA CUBIERTO EN OTRAS ESCENAS (no repetir):
{{already_covered_summary}}

PROHIBIDO REVELAR TODAVÍA (pertenece a escenas posteriores):
{{forbidden_reveals}}

ESCENA ANTERIOR: {{prev_scene_tail}}

INICIO DE LA ESCENA SIGUIENTE (no lo adelantes): {{next_scene_opening}}

TEXTO ACTUAL:
"""
{{current_scene_text}}
"""

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "la Escena {{scene_id}} completa y ampliada, con al menos {{min_scene_words}} palabras"
}
