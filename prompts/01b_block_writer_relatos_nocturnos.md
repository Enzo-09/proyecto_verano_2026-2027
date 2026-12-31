Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}, español neutro latinoamericano fluido y pausado para escuchar de noche).

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista: "{{protagonist_entity}}" | Escenario/momento: "{{era_and_setting}}"
- Beats: {{scene_beats}}
- Detalles clave: {{scene_key_facts}}
- Detalles exclusivos de esta escena: {{assigned_exclusive_facts}}

CONTINUIDAD FÍSICA Y LEDGER ANTI-REPETICIÓN:
- Resumen previo (1 línea): {{last_two_sentences}}
- Estado físico y escenario activo (ubicación, postura, ropa, luz, clima y objetos): {{active_props_and_setting}}
- Ya cubierto (NO repetir ni reiniciar): {{covered_facts}}
- Últimas imágenes, metáforas y adjetivos sensoriales usados (NO reutilizar en bloques consecutivos): {{used_imagery}}

REGLAS OBLIGATORIAS ("RELATOS NOCTURNOS"):
1. CERO DIGRESIONES ENCICLOPÉDICAS, HISTÓRICAS O DOCUMENTALES (NO NEGOCIABLE): PROHIBIDO insertar explicaciones históricas o coloniales ("siglo XVI", "época colonial"), trivia geográfica o zoológica ("particularmente abundante en la región", "venado rojo", "perros guardianes del hato", "fauna local") o tono didáctico/documental. CADA ORACIÓN debe avanzar la atmósfera nocturna, la percepción sensorial o la tensión inmediata del protagonista.
2. COHERENCIA GEOGRÁFICA, LÉXICA Y ESPAÑOL NATIVO: mantén un único registro regional coherente con el escenario fijado (español neutro latinoamericano o rioplatense consistente; PROHIBIDO mezclar "coche" + "Popayán" + "hato" + "coyote" + "otoño"). PROHIBIDOS calcos robóticos del inglés ("en lo que ahora llamamos", "evidencia convincente", "tejiendo un tapiz", "en última instancia", "tomas un paso", "en el sentido tradicional", "una elección sartorial poco común", "haciendo su camino"), tokens en inglés (`BC`, `AD`, `BCE`, `CE`, `Evidence`, `Scene`), errores gramaticales ("durante de", "me devolvía al reflejo") y clichés de terror/IA ("el aire era denso", "un silencio ensordecedor", "el silencio era ensordecedor", "como ojos vacíos", "espectros silenciosos", "silencio casi palpable", "cala los huesos", "sin embargo, el destino...", "en el corazón de...").
3. TIEMPO VERBAL ÚNICO (`narrative_tense`: {{narrative_tense}}) Y PERSPECTIVA FIJA: mantén ESTRICTAMENTE el mismo tiempo verbal (`past` = pasado o `present` = presente) en TODAS las oraciones del bloque. PROHIBIDO saltar de presente a pasado o reiniciar una escena ya ocurrida (ej. volver a llegar a la estación). Mantén exactamente la misma perspectiva (1.ª o 2.ª persona) del Bloque 1, con ritmo inmersivo y cero gore.
4. CONSISTENCIA DE ANCLAS INTERNAS Y CONTINUIDAD FÍSICA: respeta al 100% las horas exactas (ej. si Escena 1 fijó las 3:17 AM, jamás la cambies a 3:00 AM), años, sujetos/vehículos principales (jamás alucines sustantivos ajenos como "el can" en vez de "el tren") y movimiento/velocidad (no contradigas "avanza lentamente" con "a toda velocidad" sin narrar la aceleración). Respeta ubicación, postura, prendas, luz, clima y objetos del bloque previo. No repitas las últimas 3 metáforas, adjetivos sensoriales ni verbos de apertura en bloques consecutivos.
5. PUNTUACIÓN AMIGABLE PARA TTS: oraciones claras y fluidas de 10 a 22 palabras; evita paréntesis anidados, exceso de rayas (—) y abreviaturas ambiguas (escribe "número", "kilómetros", "metros", "años", "doctor"). Sin Markdown ni corchetes.
6. CIERRE OBLIGATORIO: el bloque DEBE cerrar en oración completa terminada en punto (.), signo de interrogación (?) o exclamación (!), respetando siempre los signos de apertura ¿ y ¡ cuando corresponda. Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "ubicación exacta, postura, prendas, fuente de luz, clima y objetos activos al cierre",
  "new_facts_or_names_introduced": ["personajes, lugares o pistas nuevas"],
  "used_imagery": ["metáforas, adjetivos sensoriales y verbos de apertura usados aquí para el ledger anti-repetición"]
}
