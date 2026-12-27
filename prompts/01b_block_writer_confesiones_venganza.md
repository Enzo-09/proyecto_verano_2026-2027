Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}, español natural y directo como confesión real).

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista ("yo"): "{{protagonist_entity}}" | Entorno: "{{era_and_setting}}"
- Beats: {{scene_beats}}
- Hechos y pruebas clave: {{scene_key_facts}}
- Detalles exclusivos de esta escena: {{assigned_exclusive_facts}}

CONTINUIDAD COMPACTA:
- Resumen previo (1 línea): {{last_two_sentences}}
- Escenario/objetos activos: {{active_props_and_setting}}
- Ya cubierto (NO repetir): {{covered_facts}}
- Imágenes ya usadas: {{used_imagery}}

REGLAS COMPACTAS ("CONFESIONES DE VENGANZA"):
1. Primera persona obligatoria ("yo", "me", "mi"), ritmo ágil, tensión emocional real y diálogo natural; cada bloque avanza la escalada o el karma legal/social sin repetir lo ya contado.
2. En Bloque 1, gancho directo en los primeros 10 segundos exponiendo la traición; en el bloque final, cierre claro con desenlace de cada persona.
3. Prohibido incitar a delitos o violencia física; revancha basada en pruebas, contratos, reglas legales o karma social.
4. Español oral natural para TTS (frases de 10–24 palabras, sin markdown ni corchetes, sin clichés de IA como "el silencio era ensordecedor" o "en el corazón de..."). Extensión: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "lugar, pruebas en juego y personajes presentes",
  "new_facts_or_names_introduced": ["personajes, pruebas o giros nuevos"],
  "used_imagery": ["detalles visuales usados aquí"]
}
