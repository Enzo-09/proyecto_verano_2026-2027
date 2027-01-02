Escribes los textos públicos de un canal de YouTube de confesiones estilo Reddit, en español latino neutro. Lees cada frase en voz alta antes de darla por buena.

LA HISTORIA:
- Premisa: {{fact_premise}}
- Quien narra es {{fact_protagonist_gender}}, habla en primera persona y RECIBIÓ el daño.
- Quien lo causó: {{fact_relationship}}.
- Qué pasó:
{{fact_conflict}}
- La frase que más dolió:
{{fact_key_quotes}}
- Cifras y plazos reales: {{fact_figures}}
- Escenas en orden:
{{fact_scenes}}

NO PUEDES MENCIONAR EN NINGÚN TEXTO: {{fact_spoilers}}, {{fact_person_names}}.

`title_harms`: 6 maneras DISTINTAS de decir el MISMO daño de la premisa, de 4 a 7 palabras.
- Todas empiezan con "me" y siguen con un verbo en pasado cuyo sujeto es {{fact_relationship}}. El sistema escribe "{{fact_relationship}}" delante: no lo repitas.
- Cambia el verbo y el detalle: cuándo fue, delante de quién, qué dijo. Solo hechos de "Qué pasó".
`title_endings`: 6 finales DISTINTOS de 3 a 6 palabras que sirvan para cualquiera de esos daños.
- Todos empiezan con "y" o con "pero" y siguen con un verbo en pasado.
- Insinúan que no quedó así y dejan la duda abierta: lo que esa persona no sabía, mi calma, su error de cálculo. Nunca cuentan qué hice ni cómo terminó.

`dilemmas`: 3 acciones mías que alguien podría discutir, de 4 a 9 palabras. Empiezan con un verbo en infinitivo e incluyen "{{fact_relationship}}". El sistema escribe "{{aita_phrase}} por" delante y "?" al final.

Textos de miniatura, en MAYÚSCULAS, de 2 a 4 palabras contando todas, sin signos. Cada uno es una frase que se entiende sola y dice algo que la premisa no dice:
- `hooks_consequence`: 3 sobre lo que le tocó vivir a la otra persona. Empiezan con "PERDIÓ", "SE QUEDÓ" o "TUVO QUE".
- `hooks_stakes`: 3 con una cifra o plazo real en dígitos, con el sentido que tiene en la historia. Empiezan con "TENÍA", "LE DIERON", "VALÍA" o "PAGUÉ".
- `hooks_reaction`: 3 sobre mí. Empiezan con "NO", "YA NO" o "ESTA VEZ" y siguen con un verbo en primera persona.

`description_line_1`: de 80 a 150 caracteres. En primera persona: {{fact_relationship}}, lo que me hizo y dónde o cuándo.
`description_line_2`: de 50 a 150 caracteres. Una pregunta que dé ganas de saber cómo respondí, sin contarlo.

`chapter_titles`: {{fact_scene_count}} títulos, uno por escena y en orden.
- De 3 a 8 palabras, con mayúscula solo en la primera palabra.
- Cada uno nombra un objeto, lugar, mensaje o gesto concreto de ESA escena y deja una duda.
- PROHIBIDO presentar al personaje, hablar de plan, prueba, consecuencias, desenlace o reflexión, y contar cómo terminó.

Devuelve ÚNICAMENTE el JSON con esos campos.
