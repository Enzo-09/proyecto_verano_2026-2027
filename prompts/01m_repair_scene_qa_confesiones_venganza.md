Corriges fallos ÚNICAMENTE en la Escena {{scene_id}} de {{total_scenes}} de "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}).

FALLOS A CORREGIR:
{{failure_details}}

QUÉ HACER:
- {{continuity_advance_instruction}}
- Reescribe la escena con ~{{target_words}} palabras. Mantén trama, montos, pruebas, orden de los hechos y toda réplica o mensaje de WhatsApp entre comillas dobles (`"..."`) ajeno a los fallos.
- SEGUNDA VOZ: conserva cada `[VOZ_FEMENINA]` pegado a su réplica y agrégalo antes de la comilla de apertura en las réplicas nuevas dichas por una mujer que no sea quien narra. Nunca en otras.
[[APERTURA]]
- APERTURA: pregunta AITA una sola vez, con el comienzo que fija CAST_BIBLE, sobre lo que hiciste y cerrada con `?` antes de cualquier cita; después, el detonante. Antes se lee la tarjeta "{{intro_card_title}}": no repitas sus palabras clave. Nada de "descubrí que me humilló". PROHIBIDO contar la venganza, sus consecuencias o cómo estás hoy.
[[/APERTURA]]
[[ACTO_4]]
- ACTUALIZACIONES: esta escena ES el Acto 4, la ÚNICA con actualizaciones, y DEBE contener **EXACTAMENTE 2 bloques de actualización**, en párrafos separados. Consérvalas si ya están:
  1. Ejecución del plan y reacción inmediata. Luego un párrafo que empieza literalmente con `Actualización:` (primera consecuencia e intento de manipulación del antagonista).
  2. Un párrafo que empieza literalmente con `Segunda actualización, tres meses después:` (consecuencia final, arrepentimiento tardío y rechazo sereno del narrador).
[[/ACTO_4]]
[[NO_ACTO_4]]
- PROHIBIDO AGREGAR ACTUALIZACIONES: van en la Escena {{act4_scene_id}}. Si el texto trae un párrafo que empieza con "Actualización" o "Segunda actualización", elimínalo completo.
[[/NO_ACTO_4]]
[[ANTES_DEL_ACTO_4]]
- NO ADELANTES EL DESENLACE: termina con el conflicto abierto, sin saltar semanas o meses.
[[/ANTES_DEL_ACTO_4]]
[[NARRATOR_OUTRO]]
- CIERRE `narrator_outro`: solo el comentario final del narrador. No narres hechos nuevos ni vuelvas a contar la historia.
[[/NARRATOR_OUTRO]]
- COHERENCIA: la primera vez que nombras a alguien, incluye su relación en la misma oración. Edades, horas y montos en dígitos (`35 años`, `3:00 a.m.`, `$250,000`). Una llamada se oye y un mensaje se lee. Toda réplica, también las preguntas, va entre comillas, después de punto o dos puntos, con verbo limpio (`"[réplica]", me dijo.`).
- No empieces más del {{max_same_starter_pct}}% de las oraciones igual.

DIRECTIVA OBLIGATORIA DE ESPAÑOL ORAL NATURAL: primera persona, español latino neutro ("computadora", "auto", "celular", "ustedes"), crudo y directo como un post real de Reddit, sin metáforas de novela, clima, olores, paisajes ni recuerdos familiares ajenos a la trama. El tiempo solo avanza: nunca un "martes pasado" después de "al día siguiente". Sin años ni datos históricos. Sin `;`, `—`, paréntesis, emojis, barras, Markdown ni abreviaturas. Termina en oración completa.

{{forbidden_repeated_phrases_block}}{{cast_bible_block}}{{scene_scope_block}}PROHIBIDO REVELAR TODAVÍA (pertenece a escenas posteriores):
{{forbidden_reveals}}

ESCENA ANTERIOR: {{prev_scene_tail}}

ESCENA {{scene_id}} A REPARAR:
"""
{{failed_scene_text}}
"""

Devuelve ÚNICAMENTE JSON válido (deja en `null` los campos opcionales):
{
  "narration_text": "la Escena {{scene_id}} completa y corregida",
  "chapter_title": null,
  "visual_prompt": null
}
