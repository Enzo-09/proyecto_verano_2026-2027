Reescribes ÚNICAMENTE la Escena {{scene_id}} de {{total_scenes}} de una confesión contada en primera persona (español latino neutro). Problema: {{problem}}

ESTRUCTURA OBLIGATORIA, en párrafos separados y en este orden:
1. **Desenlace inmediato:** lo que ya cuenta el texto original, con sus réplicas. Si quedó cortado, ciérralo con una oración completa.
2. Un párrafo que empieza literalmente con `Actualización:`. Días o semanas después: el karma concreto del antagonista (qué pierde, quién lo decide) y una réplica suya.
3. Un párrafo que empieza literalmente con `Segunda actualización, tres meses después:`. El antagonista busca contacto o reconciliación, quien narra lo rechaza con firmeza en una réplica textual, y la historia se cierra.

REGLAS ESTRICTAS:
- Entre {{min_words}} y {{max_words}} palabras en total. Son EXACTAMENTE 2 actualizaciones: escribe los dos encabezados tal cual, una sola vez cada uno.
- Al menos el 30% de las palabras es diálogo directo entre comillas dobles ("..."). Hablan las dos partes.
- Conserva hechos, montos, pruebas y orden de los hechos. Solo personajes de CAST_BIBLE: PROHIBIDO inventar nombres propios de personas o empresas. Quien narra sigue en primera persona ("yo").
- Pon `[VOZ_FEMENINA]` pegado a la comilla de apertura solo en réplicas de una mujer que no sea quien narra. Ningún otro corchete.
- Cada párrafo cuenta hechos: nada de clima, olores ni paisajes.
- Sin títulos, rayas, paréntesis ni Markdown. Termina en oración completa.

{{cast_bible_block}}NO REPITAS frases de 4 o más palabras de la escena anterior, que termina así: "{{prev_scene_tail}}"

TEXTO ACTUAL:
"""
{{scene_text}}
"""

Responde SOLO con la escena completa reescrita, sin comentarios, encabezados extra ni JSON.
