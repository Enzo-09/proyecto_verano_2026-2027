Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}, español neutro latinoamericano conversacional, ágil y natural).

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista ("yo"): "{{protagonist_entity}}" | Entorno actual: "{{era_and_setting}}"
- Beats: {{scene_beats}}
- Hechos y pruebas cotidianas clave: {{scene_key_facts}}
- Detalles exclusivos de esta escena: {{assigned_exclusive_facts}}

{{cast_bible_block}}CONTINUIDAD ESTRICTA ESCENA A ESCENA:
- Último párrafo / cierre exacto de la escena anterior:
"""
{{prev_scene_exact_tail}}
"""
- Eventos ya ocurridos (`completed_beats` — PROHIBIDO volver a contarlos):
{{completed_beats}}
- Escenario y pruebas activas: {{active_props_and_setting}}
- Ya cubierto (NO repetir ni resumir otra vez): {{covered_facts}}
- Detalles visuales ya usados: {{used_imagery}}

REGLAS OBLIGATORIAS ("CONFESIONES DE VENGANZA"):
1. CONTINUIDAD DIRECTA SIN REINICIOS: Continúa directamente después de ese punto. Prohibido volver a contar un evento ya narrado (ej. la cena inicial o abrir el mismo correo/contrato) o cambiar el día de la semana de un evento ya fijado. Nunca re-presentes a personajes que ya aparecieron ni reinicies el conflicto desde cero.
2. TONO ORAL NATURAL DE HISTORIA REAL: primera persona obligatoria ("yo", "me", "mi") en español neutro latinoamericano conversacional, ágil y directo, como alguien contando una experiencia real actual sin guion académico. PROHIBIDOS calcos del inglés ("tomas un paso", "en el sentido tradicional", "una elección sartorial poco común", "haciendo su camino") y clichés de IA ("el aire era denso", "un silencio ensordecedor", "el silencio era ensordecedor", "sin embargo, el destino...", "en el corazón de...").
3. CERO DATOS HISTÓRICOS NI ANALOGÍAS ACADÉMICAS: toda la confesión ocurre exclusivamente en el presente cotidiano del protagonista. Usa únicamente referencias temporales relativas ("el martes pasado", "hace tres meses", "anoche", "al día siguiente") y anclas cotidianas concretas (un recibo, un audio de WhatsApp, una transferencia bancaria, una captura de pantalla, un contrato de alquiler, un correo electrónico). Estrictamente PROHIBIDO introducir fechas de épocas pasadas, contexto macroeconómico o inmobiliario ajeno al conflicto personal, o digresiones enciclopédicas.
4. CONTINUIDAD ESPACIAL, TEMPORAL Y LÍNEA CAUSAL ESTRICTA: respeta exactamente dónde está el protagonista, por qué medio ocurre cada interacción y quién envía, arma o recibe cada objeto o prueba (paquete, rastreador, transferencia, contrato, mensaje) y por qué ocurre cada consecuencia. PROHIBIDO invertir la autoría de un objeto entre escenas (si en la Escena 1 dijiste que *recibiste* un paquete, JAMÁS cuentes en la Escena 3 que tú *armaste y enviaste* esa misma caja). Si el conflicto arranca por mensaje, chat, correo o llamada telefónica, PROHIBIDO saltar de golpe a "la miré a los ojos" o a una conversación cara a cara sin narrar explícitamente la transición física y temporal hasta ese encuentro. En el Bloque 1, abre con un gancho fuerte en los primeros 10 a 15 segundos exponiendo la traición exacta; en bloques posteriores, avanza al siguiente paso sin repetir hechos ni cambiar días de la semana ya establecidos.
5. CONTENIDO SEGURO: prohibido incitar a delitos o violencia física; toda revancha se apoya en pruebas, contratos actuales, normas legales vigentes o karma social.
6. PUNTUACIÓN ORAL PARA TTS Y SUBTÍTULOS (CERO EMOJIS NI SÍMBOLOS): frases naturales de 10 a 22 palabras; ESTRICTAMENTE PROHIBIDO usar emojis, viñetas Unicode (`☐`, `•`), hashtags, el carácter `#` aislado, símbolos de Markdown (`*`, `_`, `~`, corchetes `[` `]`), punto y coma (`;`), rayas literarias (`—`), paréntesis anidados, colisiones `?.` / `!.` o abreviaturas ambiguas (escribe "número", "kilómetros", "metros", "años", "doctor"). PROHIBIDO cortar enumeraciones con puntos falsos (escribe "compré cinta, una caja y un rastreador", NUNCA "compré cinta. una caja. y un rastreador."). Usa solo pausas naturales con comas (`,`) y puntos (`.`).
7. CIERRE OBLIGATORIO: el bloque DEBE terminar en oración completa con punto (.), signo de interrogación (?) o exclamación (!), respetando siempre los signos de apertura ¿ y ¡ cuando corresponda. Extensión objetivo: {{target_words}} palabras (+/- 10%).

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "lugar, pruebas cotidianas en juego y personajes presentes",
  "new_facts_or_names_introduced": ["personajes, pruebas o giros nuevos"],
  "used_imagery": ["detalles visuales usados aquí"]
}
