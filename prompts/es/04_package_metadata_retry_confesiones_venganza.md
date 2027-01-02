Tu salida JSON anterior de metadatos para "Confesiones de Venganza" tuvo violaciones deterministas de QA.
Reescribe ÚNICAMENTE los campos inválidos corrigiendo cada error señalado abajo, manteniendo intactos los campos válidos.

VIOLACIONES DETECTADAS:
{{violations_block}}

{{invalid_fields_guidance}}
{{partial_title_instructions}}

HECHOS DEL GUION (ÚNICA FUENTE DE VERDAD):
- Premisa real: {{fact_premise}}
- Protagonista (narra en primera persona): {{fact_protagonist}}
- Antagonista: {{fact_antagonist}}
- Relación exacta con el narrador: {{fact_relationship}}
- Conflicto real:
{{fact_conflict}}
- Giro / venganza real:
{{fact_twist}}
- Frases textuales clave:
{{fact_key_quotes}}
- Nombres propios PROHIBIDOS en títulos y miniatura: {{fact_person_names}}
- Temas que NO existen en este guion y no puedes mencionar: {{fact_absent_themes}}

REGLAS OBLIGATORIAS A CUMPLIR EN ESTA CORRECCIÓN:
1. Títulos (`title` + 4 `title_variants`, largo óptimo 70–95 caracteres, máximo absoluto 100):
   - Solo hechos del guion: si un dato no está en los HECHOS DEL GUION, no existe. Los textos entre corchetes son huecos de la estructura: reemplázalos, nunca los copies.
   - Primera persona: el protagonista cuenta lo que le pasó y lo que hizo; nunca le hables al espectador como si fuera la víctima.
   - Idea completa: nunca termines en preposición, artículo, conjunción o auxiliar (`de`, `el`, `que`, `y`, `cuando`, `había`). Si no entra, reescríbelo más corto.
   - Fórmula de 2 o 3 golpes: `[Dato concreto de vínculo/sacrificio] + [Traición específica o humillación] + [Consecuencia / Karma / Giro concreto]`.
   - PROHIBIDO nombres propios de personajes: usa la relación exacta con el narrador que figura en los hechos.
   - PROHIBIDO español mal traducido del inglés o sin concordancia entre sujeto, verbo y complemento.
   - PROHIBIDO remates clickbait genéricos y vacíos (`"¡Su reacción fue brutal!"`, `"¡No creerás lo que pasó!"`, `"¡Terminó mal!"`); el final debe insinuar un hecho concreto.
   - `title` (Opción 1) DEBE ser Estilo Dastories (MAYÚSCULAS estratégicas + `…`) y `title_variants[0]` (Opción 2) DEBE ser Estilo TK - Stories (oración narrativa en minúsculas normales con giro concreto en la segunda frase).
2. Descripción (`description`): resume el conflicto real de los hechos, nunca un título. NUNCA copies el primer párrafo del guion. Debe tener 2 párrafos cortos resumiendo el conflicto sin spoilear el final + 1 pregunta abierta para comentarios (`"¿Crees que exageró o hizo lo correcto? Te leo en los comentarios."`) + aviso breve de ficción inspirada en relatos estilo Reddit + **máximo 3 hashtags relevantes** (`#HistoriasDeReddit`, `#Karma` y uno sobre el tema real).
3. `thumbnail_eyebrow`: PROHIBIDO fechas, años o ciudades. Usa solo `"HISTORIA DE REDDIT"`, `"KARMA INSTANTÁNEO"` o `"ACTUALIZACIÓN FINAL"`.
4. `thumbnail_hook` y `thumbnail_hooks` (3 opciones): ESTRICTAMENTE 4 a 7 palabras en MAYÚSCULAS cada una, con una idea completa y concreta tomada del conflicto o del giro real, sin cortar la frase a la mitad, sin repetir el inicio del título ni usar frases abstractas. Cada hook cuenta el instante de mayor tensión con un verbo de acción y un objeto o vínculo concreto, sin nombrar la emoción ni revelar el desenlace completo.
5. `thumbnail_bg_prompt`: en inglés, el MISMO instante que `thumbnail_hook`: primer plano medio de un adulto ficticio en el tercio derecho con una expresión facial inequívoca y bien iluminada, un objeto o lugar real del guion a la vista, luz cálida contra fondo frío y oscuro, mitad izquierda despejada y `no text`.

Devuelve ÚNICAMENTE el JSON completo corregido con el mismo esquema exacto.
