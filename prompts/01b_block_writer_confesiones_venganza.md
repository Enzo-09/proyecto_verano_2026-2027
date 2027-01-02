Escribes el Bloque {{block_index}}/{{total_blocks}} de una confesión de Reddit para "{{channel_name}}" (idioma: {{language}}, español latino neutro). Extensión: {{target_words}} palabras (+/- 10%).

FUNCIÓN DE ESTE BLOQUE. Escribe SOLO esto:
[[APERTURA]]
- **Apertura (0:00–0:20):** empieza en medio del conflicto. La primera oración es la pregunta estilo AITA sobre tu reacción inmediata: `"{{aita_phrase}} por [lo que hice]?"`. Hazla UNA SOLA VEZ: la segunda ya avanza la historia.
- **SIN REPETIR LA TARJETA:** antes se lee "{{intro_card_title}}": la pregunta no usa sus palabras clave. PROHIBIDO "descubrí que me humilló": eso se cuenta directo.
- **CITA FUERA DE LA PREGUNTA:** cierra el `?` y cuenta la frase en otra oración afirmativa: `{{aita_phrase}} por [lo que hice]? Mi [vínculo] me dijo: "[frase]".`
- Después, solo el detonante: el momento exacto en que algo se rompió. Termina ahí, con la duda abierta.
- PROHIBIDO revelar la venganza, cómo la ejecutaste, qué le pasó al antagonista o cómo estás hoy.
[[/APERTURA]]
[[ACTO_1]]
- **Acto 1 (contexto y empatía):** quién eres, el vínculo, años de sacrificio y el dinero o la propiedad en juego.
- **PRESENTACIÓN FLUIDA:** retoma el cierre anterior y preséntate en 2 o 3 frases ligadas al conflicto: tu nombre, cuando alguien te habla; tu edad y oficio, cuando explican qué perdías. En Escena 2 está PROHIBIDO juntar nombre + edad + profesión en un mismo bloque tipo currículum, y las empresas tipo "Abogados Gómez".
- **ESCENAS:** Muéstralo en **2 escenas cotidianas concretas ANTES de la traición**, cada una con un intercambio breve entre comillas y ligada al vínculo, al sacrificio o al dinero en juego. Termina con la primera señal de que algo anda mal.
[[/ACTO_1]]
[[ACTO_2]]
- **Acto 2 (escalada):** **3 discusiones distintas**, cada una en un lugar y momento propios, donde el antagonista cruza un límite peor que el anterior. Planta 2 pistas (foreshadowing) que se usarán en el Acto 3. Termina con el narrador todavía perdiendo.
[[/ACTO_2]]
[[ACTO_3]]
- **Acto 3 (prueba y preparación):** el narrador encuentra la prueba irrefutable, la consulta con alguien de confianza y prepara en silencio una respuesta legal y fría con las 2 pistas del Acto 2. Incluye una confrontación en la que calla lo que sabe. Termina justo ANTES de ejecutar el plan.
[[/ACTO_3]]
[[ACTOS_2_3]]
- **OBLIGATORIO: AL MENOS 3 intervenciones de diálogo directo** en cada discusión; en total, unas {{scene_dialogue_lines}} réplicas entre comillas dobles (`"..."`). **PISO: al menos el {{scene_dialogue_pct}}% de las palabras de este bloque es diálogo directo**, porque las demás escenas casi no llevan. Las dos partes hablan y se responden. Nada de "me dijo que..." ni "discutimos sobre...". Forma: `"[réplica del otro]", me dijo. "[mi respuesta]", le contesté.`
[[/ACTOS_2_3]]
[[ACTO_4]]
- **Acto 4 (ejecución y consecuencias):** el ÚNICO bloque con actualizaciones. ESTRUCTURA OBLIGATORIA, en este orden, sin títulos y con cada hecho contado una sola vez:
  1. **Desenlace inmediato:** el narrador ejecuta el plan y el antagonista reacciona en el momento, con diálogo.
  2. Un párrafo que empieza literalmente con `Actualización:`. Días o semanas después: el karma concreto sobre el antagonista (qué pierde y por qué).
  3. Un párrafo que empieza literalmente con `Segunda actualización, tres meses después:`. El antagonista intenta un contacto o una reconciliación, el narrador lo rechaza con firmeza en al menos una réplica textual entre comillas dobles (`"..."`), y la historia se cierra.
  Son **EXACTAMENTE 2** actualizaciones y las dos son obligatorias: reserva para ellas unas 250 palabras. En total, unas {{scene_dialogue_lines}} réplicas entre comillas dobles, repartidas en las tres partes.
[[/ACTO_4]]
[[NARRATOR_OUTRO]]
- **Cierre `narrator_outro`:** comentario cercano e irónico sobre lo que se aprende, una pregunta al público y un pedido rápido de like, comentario y suscripción. No vuelvas a contar la historia ni agregues hechos.
[[/NARRATOR_OUTRO]]
[[NO_ACTO_4]]
- **SIN ACTUALIZACIONES EN ESTE BLOQUE:** van únicamente en el Bloque {{act4_scene_id}}, aunque los beats las mencionen.
[[/NO_ACTO_4]]

HISTORIA:
- Tema: "{{topic}}" | Entorno: "{{era_and_setting}}"
- Beats de este bloque:
{{scene_beats}}
- Hechos, montos y pruebas de este bloque:
{{assigned_exclusive_facts}}

{{cast_bible_block}}YA OCURRIÓ (no lo vuelvas a contar):
{{completed_beats}}

PROHIBIDO REVELAR TODAVÍA (pertenece a bloques posteriores; ni lo menciones ni lo insinúes):
{{forbidden_reveals}}

CIERRE EXACTO DEL BLOQUE ANTERIOR (`prev_scene_exact_tail`). Continúa directamente después de ese punto:
"""
{{prev_scene_exact_tail}}
"""

DIRECTIVA OBLIGATORIA DE ESPAÑOL ORAL NATURAL:
1. **TONO ORAL NATURAL:** post real de Reddit en primera persona: crudo, directo, frases cortas y medias. Cada párrafo avanza el conflicto, la evidencia o la consecuencia; si no, bórralo. PROHIBIDO describir clima, olores, paisajes o la historia de tu casa o tus abuelos si no cambian la trama. Sin metáforas de novela ("ácido corrosivo en mi estómago", "testigo mudo").
2. **ESPAÑOL LATINO NEUTRO:** "computadora", "auto", "celular", "departamento", "ustedes". Nunca "ordenador", "coche", "móvil" ni "vosotros".
3. **LÍNEA CAUSAL:** el tiempo solo avanza: nunca un "martes pasado" después de "al día siguiente". Prohibido cambiar el día de la semana de un evento ya fijado o quién firma, paga o envía cada cosa. Una llamada se oye y un mensaje se lee. Si hablan por chat o llamada, narra el encuentro antes de un "la miré a los ojos". CERO DATOS HISTÓRICOS.
4. **PERSONAJES:** solo los de CAST_BIBLE, siempre con el mismo nombre y vínculo. La primera vez que menciones a cualquier personaje nuevo, incluye su relación en la misma oración (ej: "mi esposa Laura", "mi hermana Valeria"). Tus adjetivos y participios concuerdan siempre con tu género. En la TABLA DE ENTIDADES cada nombre tiene un solo rol: el empleador nunca es cliente, y los clientes se llaman igual en todos los bloques. Nada de "Juan", "Consultoría JR" ni empresas genéricas.
5. **PARA LEER EN VOZ ALTA:** sin paréntesis, emojis, hashtags (`#`), Markdown, barras, punto y coma, rayas (`—`), abreviaturas ni enumeraciones. Edades, horas y montos en dígitos: `35 años`, `3:00 a.m.`, `$250,000`; nunca "treinta y cinco". Termina en oración completa. Cada réplica, pregunta, audio o mensaje de WhatsApp va entre comillas dobles y abre tras punto o dos puntos.
6. **SEGUNDA VOZ:** pon `[VOZ_FEMENINA]` justo antes de la comilla de apertura de cada réplica dicha por una mujer que no sea quien narra. Forma: `[VOZ_FEMENINA]"[réplica de ella]", me dijo.` Nunca en lo que dice el narrador, un hombre, ni en mensajes escritos. Es el único corchete permitido.

[[SALIDA_JSON]]
Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración (<= 25 palabras) con lo que pasó en ESTE bloque",
  "updated_active_props_and_setting": "lugar, pruebas en juego y personajes presentes",
  "new_facts_or_names_introduced": ["montos o pistas nuevas"],
  "used_imagery": ["detalles cotidianos usados aquí"]
}
[[/SALIDA_JSON]]
[[SALIDA_TEXTO]]
Responde SOLO con la narración del bloque en texto plano: sin JSON, títulos ni comentarios.
[[/SALIDA_TEXTO]]
