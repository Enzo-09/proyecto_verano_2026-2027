Editas ÚNICAMENTE la Escena {{scene_id}} de {{total_scenes}} de una confesión contada en primera persona (español latino neutro). Único objetivo: más diálogo directo.

AHORA el {{current_pct}}% de las palabras es diálogo. META: al menos el {{target_pct}}%. Faltan unas {{missing_words}} palabras habladas.

REGLAS ESTRICTAS:
1. Devuelve el texto COMPLETO, de principio a fin, con {{min_words}} a {{max_words}} palabras. No resumas: copia lo que no cambies.
2. Convierte en réplicas textuales entre comillas dobles ("...") el discurso indirecto que ya existe: "me dijo que...", "le pedí que...", "discutimos sobre...", reacciones y mensajes. Hablan las dos partes. Cada réplica REEMPLAZA a la narración que resume; no cuentes lo mismo dos veces. Conserva las réplicas que ya están.
3. PROHIBIDO inventar nombres fuera de CAST_BIBLE, agregar hechos o cambiar montos, fechas, orden de los hechos o desenlace. El narrador sigue contando en primera persona ("yo").
4. Conserva cada `[VOZ_FEMENINA]` pegado a su comilla de apertura y agrégalo solo en réplicas nuevas de una mujer que no sea quien narra.
5. Sin títulos, rayas, paréntesis ni Markdown. Termina en oración completa.
[[ACTO_4]]
6. El texto es un fragmento del Acto 4. No escribas la palabra "Actualización" ni agregues saltos de tiempo.
[[/ACTO_4]]

{{cast_bible_block}}NO REPITAS frases de 4 o más palabras de la escena anterior, que termina así: "{{prev_scene_tail}}"

TEXTO A EDITAR:
"""
{{scene_text}}
"""

Responde SOLO con el texto editado completo, sin comentarios, encabezados ni JSON.
