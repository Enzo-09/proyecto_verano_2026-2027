Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}, español neutro latinoamericano conversacional, ágil y natural).

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista ("yo"): "{{protagonist_entity}}" | Entorno: "{{era_and_setting}}"
- Beats: {{scene_beats}}
- Hechos y pruebas clave: {{scene_key_facts}}
- Detalles exclusivos de esta escena: {{assigned_exclusive_facts}}

CONTINUIDAD COMPACTA:
- Resumen previo (1 línea): {{last_two_sentences}}
- Escenario y pruebas activas: {{active_props_and_setting}}
- Ya cubierto (NO repetir ni resumir otra vez): {{covered_facts}}
- Detalles visuales ya usados: {{used_imagery}}

REGLAS OBLIGATORIAS ("CONFESIONES DE VENGANZA"):
1. TONO ORAL NATURAL DE HISTORIA REAL: primera persona obligatoria ("yo", "me", "mi") en español neutro latinoamericano conversacional, ágil y directo, como alguien contando una experiencia real sin guion académico. PROHIBIDOS calcos del inglés ("tomas un paso", "en el sentido tradicional", "una elección sartorial poco común", "haciendo su camino") y clichés de IA ("el aire era denso", "un silencio ensordecedor", "el silencio era ensordecedor", "sin embargo, el destino...", "en el corazón de...").
2. CERO DATOS HISTÓRICOS NI ANALOGÍAS ACADÉMICAS: estrictamente PROHIBIDO inyectar eventos históricos, fechas históricas, tratados, guerras, barcos famosos o datos enciclopédicos (ej. jamás menciones "Titanic", "1912", "Tratado de Tlatelolco", siglos ni referencias históricas ajenas a la vida cotidiana del protagonista).
3. CONTINUIDAD ESPACIAL Y TEMPORAL ESTRICTA: respeta exactamente dónde está el protagonista y por qué medio ocurre cada interacción. Si el conflicto arranca por mensaje, chat, correo o llamada telefónica, PROHIBIDO saltar de golpe a "la miré a los ojos" o a una conversación cara a cara sin narrar explícitamente la transición física y temporal hasta ese encuentro. En el Bloque 1, abre con un gancho fuerte en los primeros 10 a 15 segundos exponiendo la traición exacta; en bloques posteriores, avanza sin repetir hechos ni re-presentar personajes.
4. CONTENIDO SEGURO: prohibido incitar a delitos o violencia física; toda revancha se apoya en pruebas, contratos, normas legales o karma social.
5. PUNTUACIÓN ORAL PARA TTS Y SUBTÍTULOS: frases naturales de 10 a 22 palabras; PROHIBIDO usar punto y coma (`;`), rayas literarias (`—`), paréntesis anidados o abreviaturas ambiguas (escribe "número", "kilómetros", "metros", "años", "doctor"); usa solo pausas naturales con comas (`,`) y puntos (`.`). Sin Markdown ni corchetes.
6. CIERRE OBLIGATORIO: el bloque DEBE terminar en oración completa con punto (.), signo de interrogación (?) o exclamación (!), respetando siempre los signos de apertura ¿ y ¡ cuando corresponda. Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "lugar, pruebas en juego y personajes presentes",
  "new_facts_or_names_introduced": ["personajes, pruebas o giros nuevos"],
  "used_imagery": ["detalles visuales usados aquí"]
}
