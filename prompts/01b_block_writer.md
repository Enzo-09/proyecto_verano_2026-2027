Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}).

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista: "{{protagonist_entity}}" | Época/escenario: "{{era_and_setting}}"
- Beats: {{scene_beats}}
- Hechos clave: {{scene_key_facts}}
- Hechos exclusivos de esta escena: {{assigned_exclusive_facts}}
- Plan del bloque: {{current_block_json}}
- PROHIBIDO cambiar de escenario, época o protagonista.

CONTINUIDAD COMPACTA:
- Resumen acumulado (1 línea): {{rolling_summary}}
- Escenario/objetos activos: {{active_props_and_setting}}
- Última oración previa: {{last_120_words}}
- Ya cubierto (NO repetir): {{covered_facts}}
- Imágenes ya usadas: {{used_imagery}}
- Hechos/citas ya usados: {{used_facts_and_quotes}}
- Referencia de época: {{historical_card_json}}
- Entidades/fechas de este bloque: {{fact_sheet_json}}

REGLAS COMPACTAS:
1. NINGUNA sección puede re-introducir la premisa principal ni repetir hechos, fechas o imágenes previas (`covered_facts` / `used_imagery`).
2. Si `block_index > 1`, continuá directamente desde la última oración sin reiniciar ni volver a presentar al protagonista o lugar.
3. No inventes fechas, nombres ni citas fuera de las referencias; evitá anacronismos y clichés de IA ("remains a mystery", "shrouded in mystery", "testament to", "tapestry", "delve", "the silence was deafening").
4. Prosa hablada limpia para TTS en `{{language}}` (sin markdown, encabezados ni corchetes). Extensión: {{target_words}} palabras (+/- 10%).

Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) resumiendo hasta este bloque",
  "updated_active_props_and_setting": "lugar, momento, objetos y personajes activos",
  "new_facts_or_names_introduced": ["nombres, fechas o cifras usados aquí"],
  "used_imagery": ["objetos o detalles sensoriales descritos aquí"]
}
