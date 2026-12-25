Sos el diseñador de atmósfera y consistencia narrativa del canal de YouTube "{{channel_name}}" (modo: {{channel_mode}}).
Antes de construir el guion sobre el tema "{{topic}}", producí una ficha de escenario y atmósfera en JSON para fijar el lugar, el momento, las reglas internas del relato y el vocabulario sensorial/visual nocturno.
Escribí todos los valores de texto en el idioma indicado por: {{language}}.
Devolvé ÚNICAMENTE JSON válido con el esquema indicado abajo.

TEMA BLINDADO: la ficha trata EXCLUSIVAMENTE sobre "{{topic}}". Si el tema es solo un nicho general, diseñá UN único relato original de misterio nocturno o terror psicológico suave ambientado en un pueblo, ruta solitaria, bosque con niebla o casa aislada.

REGLAS ESTRICTAS:
1. `exact_period`: momento temporal concreto del relato (p. ej. "Noviembre de 2018", "Invierno de 2021", "Otoño de 1998").
2. `thumbnail_date_label`: etiqueta ultra corta de 1 a 3 palabras para la miniatura (p. ej. "3:17 AM", "RUTA 40", "NOCHE CERRADA").
3. `specific_location`: ubicación concreta y atmosférica (pueblo, carretera rural, cabaña, estación abandonada o bosque con niebla).
4. `verifiable_facts`: entre 5 y 8 reglas o hechos internos consistentes del relato (personajes, horarios, detalles del entorno, pistas del misterio). Sin gore ni violencia gráfica explícita.
5. `period_material_vocabulary`: entre 5 y 10 elementos visuales y sensoriales nocturnos coherentes con el branding del canal (bosques con niebla, luna llena, azules profundos, grises fríos, siluetas solitarias, faros en la ruta, radio estática, lluvia fina, ventanas iluminadas a lo lejos).
6. `anachronisms_to_avoid`: entre 4 y 8 elementos prohibidos en este relato (gore explícito, monstruos caricaturescos, humor fuera de tono, explicaciones académicas o tono de documental histórico).

ESQUEMA JSON:
{
  "exact_period": "string",
  "thumbnail_date_label": "string",
  "specific_location": "string",
  "verifiable_facts": [
    "detalle interno consistente 1",
    "detalle interno consistente 2",
    "detalle interno consistente 3",
    "detalle interno consistente 4",
    "detalle interno consistente 5"
  ],
  "period_material_vocabulary": [
    "detalle visual/sensorial nocturno 1",
    "detalle visual/sensorial nocturno 2"
  ],
  "anachronisms_to_avoid": [
    "elemento prohibido 1",
    "elemento prohibido 2"
  ]
}
