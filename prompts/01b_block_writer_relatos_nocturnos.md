Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}, español fluido y evocador para escuchar de noche).

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista: "{{protagonist_entity}}" | Escenario/momento: "{{era_and_setting}}"
- Beats: {{scene_beats}}
- Detalles clave: {{scene_key_facts}}
- Detalles exclusivos de esta escena: {{assigned_exclusive_facts}}

CONTINUIDAD COMPACTA:
- Resumen previo (1 línea): {{last_two_sentences}}
- Escenario/objetos activos: {{active_props_and_setting}}
- Ya cubierto (NO repetir): {{covered_facts}}
- Imágenes ya usadas: {{used_imagery}}

REGLAS COMPACTAS ("RELATOS NOCTURNOS"):
1. Suspenso y terror psicológico suave, ritmo pausado y atmósfera sensorial nítida; mantené la misma perspectiva (1.ª o 3.ª persona cercana) desde el Bloque 1.
2. En Bloque 1, gancho inmediato en los primeros 15 segundos sin revelar el giro final; en bloques posteriores, continuá sin reiniciar ni volver a presentar personajes o lugares.
3. Prohibido gore o violencia gráfica explícita; el miedo nace de lo sugerido y la incertidumbre.
4. Español oral natural para TTS (frases de 10–24 palabras, sin markdown ni corchetes, sin clichés de IA como "el silencio era ensordecedor" o "en el corazón de..."). Extensión: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "lugar, hora, clima/luz y objetos activos",
  "new_facts_or_names_introduced": ["personajes, lugares o pistas nuevas"],
  "used_imagery": ["imágenes sensoriales nocturnas usadas aquí"]
}
