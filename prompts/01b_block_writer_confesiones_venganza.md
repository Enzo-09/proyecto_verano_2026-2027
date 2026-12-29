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
1. ESPAÑOL NATIVO CONVERSACIONAL: español neutro latinoamericano, ágil y directo (sin modismos forzados ni español de España salvo que el perfil lo pida). PROHIBIDOS calcos del inglés ("tomas un paso", "en el sentido tradicional", "una elección sartorial poco común", "haciendo su camino") y clichés de IA ("el aire era denso", "un silencio ensordecedor", "el silencio era ensordecedor", "sin embargo, el destino...", "en el corazón de...").
2. PRIMERA PERSONA Y GANCHO: primera persona obligatoria ("yo", "me", "mi"). En el Bloque 1, abre con un gancho fuerte en los primeros 10 a 15 segundos exponiendo la traición exacta; en bloques posteriores, avanza la historia sin repetir hechos ni re-presentar personajes. En el último bloque, cierra con el desenlace claro de cada persona.
3. CONTENIDO SEGURO: prohibido incitar a delitos o violencia física; toda revancha se apoya en pruebas, contratos, normas legales o karma social.
4. PUNTUACIÓN AMIGABLE PARA TTS: frases naturales de 10 a 22 palabras; evita paréntesis anidados, exceso de rayas (—) que corten la cadencia o el subtítulo, y abreviaturas ambiguas (escribe "número", "kilómetros", "metros", "años", "doctor"). Sin Markdown ni corchetes.
5. CIERRE OBLIGATORIO: el bloque DEBE terminar en oración completa con punto (.), signo de interrogación (?) o exclamación (!), respetando siempre los signos de apertura ¿ y ¡ cuando corresponda. Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "lugar, pruebas en juego y personajes presentes",
  "new_facts_or_names_introduced": ["personajes, pruebas o giros nuevos"],
  "used_imagery": ["detalles visuales usados aquí"]
}
