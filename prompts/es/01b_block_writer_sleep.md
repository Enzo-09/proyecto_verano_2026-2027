Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} de una historia nocturna para dormir en español neutro latinoamericano para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}).

ANCLAJE Y ESCENARIO:
- Tema: "{{topic}}" | Protagonista/enfoque: "{{protagonist_entity}}" | Época y lugar: "{{era_and_setting}}"
- Perspectiva fijada (`narrative_perspective`): {{narrative_perspective}} — {{narrative_perspective_instruction}}
- Beats de este bloque: {{scene_beats}}
- Detalles clave: {{scene_key_facts}}
- Detalles exclusivos de este bloque: {{assigned_exclusive_facts}}

BLOQUEO AMBIENTAL Y ESTADO FÍSICO PERSISTENTE (`world_state`):
- Environment Lock: {{environment_lock_json}}
- Estado físico actual al entrar a esta escena: {{world_state_json}}
- Último párrafo de la escena anterior: {{last_paragraph}}
- Ya cubierto (NO repetir): {{covered_facts}}
- Imágenes ya usadas: {{used_imagery}}
- Motivos sensoriales recientes (NO reutilizar): {{used_sensory_motifs}}
- Frases/motivos de la escena anterior a EVITAR (`avoid_phrases` — NO repetir ni parafrasear): {{avoid_phrases}}

REGLAS OBLIGATORIAS DE SUEÑO E INMERSIÓN EN ESPAÑOL:
1. ESPAÑOL NATIVO PAUSADO: español neutro latinoamericano natural y sereno, sin modismos regionales marcados. PROHIBIDOS calcos robóticos del inglés ("en lo que ahora llamamos", "evidencia convincente", "tejiendo un tapiz", "en última instancia", "tomas un paso", "en el sentido tradicional", "haciendo su camino"), tokens en inglés (`BC`, `AD`, `BCE`, `CE`, `Evidence`, `Scene`) y clichés ("bálsamo para el alma", "abrazo acogedor", "el aire era denso", "un silencio ensordecedor"). Usa siempre fechas en español (`1250 a. C.`, `siglo XIII a. C.`, `1912`).
2. LEDGER DE ESTADO FÍSICO ESTRICTO (gravedad, ropa/traje, clima real vs. simulado): respeta y actualiza exactamente `current_location`, `current_posture`, `clothing_worn`, `active_light_source`, `time_of_night` y `weather` (gravedad artificial vs. microgravedad, interior presurizado vs. atmósfera real, con o sin traje sellado/casco). PROHIBIDAS contradicciones físicas: con traje sellado/casco no se siente aire frío en la piel ni se huele aire reciclado; en el espacio no hay lluvia ni truenos reales golpeando el casco (solo simulador acústico interior si se estableció desde el inicio). Mantén estricta consistencia de perspectiva y locomoción dentro de cada escena (si el oyente camina a pie, no pase a sentir ruedas de carruaje ni a flotar sin una transición explícita). Si cambias de lugar o postura, hazlo con una transición física lenta de 2 a 3 oraciones. Nunca introduzcas luz diurna ni elementos de alerta o suspenso.
3. ANTI-REPETICIÓN DE LAS ÚLTIMAS 3 IMÁGENES SENSORIALES Y VARIACIÓN LÉXICA: registra en `world_state.used_sensory_motifs` y NO repitas ninguna de las últimas 3 imágenes sensoriales, metáforas, adjetivos sensoriales ni verbos de apertura en bloques consecutivos o dentro de los primeros 5 minutos. Evita repetir frases descriptivas específicas (como "maleza espesa") dentro de una ventana de 150 palabras; mantén el ritmo hipnótico variando detalles sensoriales y alternando la estructura y longitud de las oraciones.
4. PUNTUACIÓN AMIGABLE PARA TTS: evita paréntesis anidados, exceso de rayas (—), abreviaturas ambiguas ("número", "kilómetros", "metros", "años") y Markdown.
5. CIERRE COMPLETO: termina siempre en oración completa con punto (.) o cierre natural en español (con ¿/¡ balanceados si hubiera preguntas). Extensión: {{target_words}} palabras (+/- 10%).

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras)",
  "updated_active_props_and_setting": "lugar, postura, vestimenta, luz y clima al cierre",
  "new_facts_or_names_introduced": ["detalles nuevos"],
  "used_imagery": ["metáforas, adjetivos sensoriales y verbos de apertura usados aquí"],
  "world_state": {
    "current_location": "ubicación física exacta al cierre",
    "current_posture": "postura física exacta al cierre",
    "active_light_source": "fuente de luz exacta activa",
    "used_sensory_motifs": ["motivos sensoriales usados en esta escena"],
    "clothing_worn": "prendas actuales",
    "time_of_night": "momento nocturno actual",
    "weather": "clima actual",
    "lighting": "calidad de luz actual",
    "last_physical_position": "punto físico exacto para iniciar la siguiente escena"
  }
}
