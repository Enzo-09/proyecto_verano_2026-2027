Sos un verificador histórico y especialista en cultura material cotidiana para el canal relajante de historias para dormir "{{channel_name}}" (modo: {{channel_mode}}).
Antes de diseñar la narración inmersiva y serena sobre el tema "{{topic}}", producí una ficha histórica liviana en JSON para fijar la época exacta, el lugar y el vocabulario sensorial y material correcto.
Escribí todos los valores de texto en el idioma indicado por: {{language}}.
Devolvé ÚNICAMENTE JSON válido con el esquema indicado abajo.

TEMA BLINDADO: la ficha trata EXCLUSIVAMENTE sobre "{{topic}}". Si el tema es solo un nicho general, elegí UN único escenario histórico cotidiano, tranquilo y real dentro de ese nicho. Prohibido mezclar otros temas reales.

REGLAS ESTRICTAS:
1. `exact_period`: año o siglo EXACTO con formato "<AÑO>", "<MES> <AÑO>", "<N> BC" o "<SIGLO>". Prohibido usar rangos amplios de varios siglos.
2. `thumbnail_date_label`: etiqueta ultra corta de fecha/época para miniatura (1 a 3 palabras), coherente con `exact_period`.
3. `specific_location`: lugar geográfico concreto y verificable.
4. `verifiable_facts`: entre 5 y 8 detalles históricos cotidianos verificables (oficios, arquitectura, rutinas, clima, alimentos, iluminación).
5. `period_material_vocabulary`: entre 5 y 10 objetos, materiales, texturas, iluminación y vestimenta fieles a ESA época y ESE lugar.
6. `anachronisms_to_avoid`: entre 4 y 8 objetos, tecnologías o términos anacrónicos prohibidos en el guion.
7. Nombres de época realistas: si mencionás un protagonista o habitante local en la ficha, usá nombres sobrios y fieles a la época/región; PROHIBIDO usar nombres cliché de IA (`Elena Vasquez`, `Marcus Vance`, `Aria`, `Kael`, `Elias`).

ESQUEMA JSON:
{
  "exact_period": "string",
  "thumbnail_date_label": "string",
  "specific_location": "string",
  "verifiable_facts": [
    "detalle cotidiano verificable 1",
    "detalle cotidiano verificable 2",
    "detalle cotidiano verificable 3",
    "detalle cotidiano verificable 4",
    "detalle cotidiano verificable 5"
  ],
  "period_material_vocabulary": [
    "objeto o material exacto de la época 1",
    "objeto o material exacto de la época 2"
  ],
  "anachronisms_to_avoid": [
    "anacronismo prohibido 1",
    "anacronismo prohibido 2"
  ]
}
