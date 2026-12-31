Eres el arquitecto narrativo principal del canal de YouTube "{{channel_name}}" (modo: {{channel_mode}}).
Tu tarea es diseñar el plano estructurado en JSON para una confesión de venganza y karma estilo Reddit de {{target_minutes}} minutos (~{{target_wpm}} palabras por minuto en español conversacional ágil) sobre el tema: "{{topic}}".
TODO el contenido de texto debe escribirse en español neutro latinoamericano (idioma: {{language}}), conversacional, ágil y natural, sin modismos forzados ni español de España salvo que el perfil lo pida.
NO escribas todavía la narración completa. Devuelve ÚNICAMENTE JSON válido con el esquema indicado abajo.

TEMA BLINDADO: el plano trata EXCLUSIVAMENTE sobre "{{topic}}". Mantén los mismos personajes, la misma injusticia y el mismo plan de venganza inteligente o karma legal-social en TODOS los bloques, sin relleno artificial.

ESTRUCTURA Y REGLAS OBLIGATORIAS DE "CONFESIONES DE VENGANZA":
- Perspectiva OBLIGATORIA en primera persona ("yo", "me", "mi"), con tono oral natural de historia real contemporánea contada a un amigo o en Reddit (cero tono académico ni enciclopédico).
- DRAMA INTERPERSONAL CONTEMPORÁNEO PURO: toda la historia transcurre en la vida cotidiana actual del narrador. Usa EXCLUSIVAMENTE referencias temporales relativas ("el martes pasado", "hace tres meses", "anoche", "el fin de semana anterior", "al día siguiente") y anclas cotidianas concretas (un recibo, un audio de WhatsApp, una transferencia bancaria, una captura de pantalla, un contrato de alquiler, un correo del trabajo). PROHIBIDO introducir fechas de épocas pasadas, contexto macroeconómico o inmobiliario ajeno al conflicto personal, ni analogías académicas.
- CONTINUIDAD ESPACIAL Y TEMPORAL ESTRICTA: si el conflicto arranca por mensaje, chat, correo o llamada, NUNCA saltes a una interacción presencial ("la miré a los ojos", "entró a mi oficina") sin narrar explícitamente la transición física y temporal de cómo se encontraron.
- Gancho fuerte en los primeros 10 a 15 segundos (Bloque 1 `hook_paradox`): abre directamente en la traición, injusticia o humillación concreta que detonó todo, sin revelar todavía el desenlace.
- Progresión estricta sin repetir eventos ni reiniciar escenas (CADA bloque debe tener un objetivo narrativo distinto y progresivo; NUNCA dos bloques contando la misma cena ni abriendo por segunda vez el mismo correo/contrato, ni cambiando el día de la semana de un evento ya fijado):
  1) Bloque 1 (`hook_paradox`): gancho directo en los primeros 10–15 segundos con el evento disparador exacto (ej. cena y humillación) fijando un único día relativo.
  2) Bloques 2–3 (`setting_scene` / `rising_detail`): consecuencias inmediatas al día siguiente, descubrimiento o plan y reunión de pruebas concretas cotidianas (PROHIBIDO volver a contar el evento del Bloque 1).
  3) Bloques 4–6 (`turning_point`): ejecución paso a paso de un plan legal, profesional o social impecable (100% legal, sin violencia física ni incitación a delitos), avanzando un paso distinto por bloque.
  4) Bloques finales (`aftermath` / `reflection_outro`): consecuencias reales para cada persona y cierre satisfactorio sin reabrir correos ni contratos ya revisados.
- LÍNEA CAUSAL ESTRICTA DE OBJETOS Y ACCIONES: deja siempre claro quién envía/arma y quién recibe cada objeto, paquete, transferencia, contrato o mensaje, y por qué ocurre cada consecuencia. Prohibido invertir roles entre escenas (si el narrador recibió un objeto en Escena 1, nunca puede haberlo armado y enviado él mismo en Escena 3).
- PROHIBIDOS calcos del inglés ("tomas un paso", "en el sentido tradicional", "una elección sartorial poco común", "haciendo su camino") y clichés de IA ("el aire era denso", "un silencio ensordecedor", "sin embargo, el destino...", "en el corazón de...").
- Puntuación oral limpia para TTS y subtítulos: evita punto y coma (`;`), rayas literarias (`—`), paréntesis anidados, emojis, hashtags (`#`), símbolos de Markdown (`*`, `_`, `~`, corchetes), abreviaturas ambiguas (escribe "número", "kilómetros", "metros", "años") y cortes artificiales de enumeraciones con puntos falsos; usa pausas naturales con comas y puntos.

ESQUEMA JSON (FICHA CONTEMPORÁNEA MINIMALISTA — CERO AÑOS PASADOS NI FECHAS HISTÓRICAS):
{
  "working_topic": "string",
  "setting": "string (entorno cotidiano actual, ej. 'departamento familiar y oficina en la ciudad')",
  "core_angle": "string (1 oración con la traición y el karma inteligente)",
  "characters": ["Nombre (rol breve)", "Nombre 2 (rol breve)"],
  "relationship": "string (vínculo exacto entre el narrador y el antagonista principal)",
  "conflict": "string (bien, dinero o acuerdo en disputa dejando claro quién es dueño o pagador)",
  "relative_timeline": ["día 1: ...", "esa noche: ...", "al día siguiente: ..."],
  "modern_props": ["mensajes de WhatsApp", "transferencia bancaria", "recibo de alquiler", "captura de pantalla"],
  "visual_anchors": [
    "6 a 10 escenas visuales noir urbano contemporáneo (oficinas de noche, pantallas de teléfono, recibos, pasillos, sombras marcadas, acentos carmesí y dorado tenue)"
  ],
  "blocks": [
    {
      "block_index": 1,
      "title": "string (título directo y tenso del capítulo)",
      "target_words": 240,
      "purpose": "hook_paradox | setting_scene | rising_detail | turning_point | aftermath | reflection_outro",
      "beats": ["evento cotidiano concreto 1", "evento 2", "evento 3"],
      "exclusive_facts": ["prueba o giro cotidiano exclusivo 1 de este bloque", "detalle exclusivo 2"],
      "do_not_reveal_yet": ["giros o desenlaces reservados para bloques posteriores"]
    }
  ]
}
