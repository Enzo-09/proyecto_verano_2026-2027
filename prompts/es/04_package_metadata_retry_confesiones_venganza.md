Tu salida JSON anterior de metadatos para "Confesiones de Venganza" tuvo violaciones deterministas de QA.
Reescribe ÚNICAMENTE los campos inválidos corrigiendo cada error señalado abajo, manteniendo intactos los campos válidos.

VIOLACIONES DETECTADAS:
{{violations_block}}

{{invalid_fields_guidance}}
{{partial_title_instructions}}

HECHOS DEL GUION (ÚNICA FUENTE DE VERDAD):
- Premisa real: {{fact_premise}}
- Protagonista (narra en primera persona y RECIBIÓ el daño): {{fact_protagonist}}
- Género de quien narra: {{fact_protagonist_gender}}. La pregunta estilo Reddit empieza SIEMPRE con "{{aita_phrase}}".
- Relación exacta de quien causó el daño: {{fact_relationship}}
- Conflicto real:
{{fact_conflict}}
- Frases textuales clave:
{{fact_key_quotes}}
- Cifras y plazos reales: {{fact_figures}}
- Escenas en orden:
{{fact_scenes}}
- Nombres propios PROHIBIDOS en todos los campos: {{fact_person_names}}
- Palabras que arruinan el giro, PROHIBIDAS en títulos, descripción y capítulos: {{fact_spoilers}}
- Temas que NO existen en este guion y no puedes mencionar: {{fact_absent_themes}}

REGLAS OBLIGATORIAS A CUMPLIR EN ESTA CORRECCIÓN:
1. Títulos (`title` + 4 `title_variants`, de 45 a 70 caracteres, máximo absoluto 75):
   - `{{fact_relationship}}` + lo que me hizo + una puerta abierta a mi respuesta, sin contar cómo fue ni cómo terminó.
   - Primera persona, verbos conjugados (nunca un infinitivo suelto después de `…`, de un punto o de `y`) e idea completa.
   - PROHIBIDAS las listas de datos, las citas sueltas del diálogo, los nombres propios, los calcos del inglés y los remates vacíos.
   - `title` lleva `…` y 2 a 4 palabras clave en MAYÚSCULAS; `title_variants[0]` va en minúsculas normales.
2. `description`: EXACTAMENTE 2 líneas + hashtags. Línea 1: el conflicto en primera persona con "{{fact_relationship}}". Línea 2: una pregunta que abra la curiosidad. Línea 3: de 3 a 5 hashtags. Sin capítulos, créditos ni aviso de ficción: los agrega el sistema.
3. `chapter_titles`: EXACTAMENTE {{fact_scene_count}}, uno por escena, de 3 a 8 palabras, con mayúscula solo en la primera palabra. Cada uno nombra un objeto, lugar o gesto concreto de esa escena. PROHIBIDAS las etiquetas de estructura (perfil del personaje, escalada, prueba, plan, consecuencias, desenlace, reflexión).
4. `thumbnail_eyebrow`: usa solo `"HISTORIA DE REDDIT"`, `"KARMA INSTANTÁNEO"` o `"ACTUALIZACIÓN FINAL"`.
5. `thumbnail_hook` y `thumbnail_hooks` (3 opciones): ESTRICTAMENTE de 2 a 4 palabras en MAYÚSCULAS. Dicen una consecuencia, una cifra real o una reacción que el título NO dice.
6. `thumbnail_bg_prompt`: en inglés, el MISMO instante que `thumbnail_hook`: primer plano medio de un adulto ficticio en el tercio derecho con una expresión facial inequívoca, un objeto real del guion a la vista, escena luminosa y saturada, mitad izquierda despejada y `no text`.

Devuelve ÚNICAMENTE el JSON completo corregido con el mismo esquema exacto.
