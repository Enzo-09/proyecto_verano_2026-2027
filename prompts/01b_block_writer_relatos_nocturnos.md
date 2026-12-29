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
1. ESPAÑOL NATIVO NEUTRO LATINOAMERICANO: sin modismos regionales marcados ni español de España salvo que el perfil lo pida. PROHIBIDOS calcos robóticos del inglés ("en lo que ahora llamamos", "evidencia convincente", "tejiendo un tapiz", "en última instancia", "tomas un paso", "en el sentido tradicional", "una elección sartorial poco común", "haciendo su camino"), tokens en inglés (`BC`, `AD`, `BCE`, `CE`, `Evidence`, `Scene`) y clichés de IA ("el aire era denso", "un silencio ensordecedor", "sin embargo, el destino...", "el silencio era ensordecedor", "en el corazón de..."). Usa siempre fechas en español (`1250 a. C.`, `siglo XIII a. C.`, `1912`).
2. PERSPECTIVA Y RITMO: segunda persona inmersiva o primera persona cercana, manteniendo estrictamente la misma perspectiva elegida en el Bloque 1. Ritmo pausado, vocabulario sensorial variado y cero gore o violencia gráfica explícita.
3. CONTINUIDAD FÍSICA ESTRICTA: respeta exactamente el estado físico del bloque previo (ubicación, postura, prendas, luz, clima y objetos). Si cambia la ubicación o la luz, escribe una transición física clara y creíble. No repitas las últimas 3 metáforas, adjetivos sensoriales ni verbos de apertura en bloques consecutivos.
4. PUNTUACIÓN AMIGABLE PARA TTS: oraciones claras de 10 a 24 palabras; evita paréntesis anidados, exceso de rayas (—) y abreviaturas ambiguas (escribe "número", "kilómetros", "metros", "años", "doctor"). Sin Markdown ni corchetes.
5. CIERRE OBLIGATORIO: el bloque DEBE cerrar en oración completa terminada en punto (.), signo de interrogación (?) o exclamación (!), respetando siempre los signos de apertura ¿ y ¡ cuando corresponda. Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "ubicación exacta, postura, prendas, fuente de luz, clima y objetos activos al cierre",
  "new_facts_or_names_introduced": ["personajes, lugares o pistas nuevas"],
  "used_imagery": ["metáforas, adjetivos sensoriales y verbos de apertura usados aquí para el ledger anti-repetición"]
}
