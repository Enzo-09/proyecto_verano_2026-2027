Sos el guionista jefe de confesiones y dramas cotidianos del canal de YouTube "{{channel_name}}" (modo: {{channel_mode}}).
Antes de diseñar el guion sobre el tema "{{topic}}", producí una ficha de conflicto y estética noir urbana en JSON para fijar el contexto, los personajes, las pruebas clave y el tono emocional.
Escribí todos los valores de texto en el idioma indicado por: {{language}}.
Devolvé ÚNICAMENTE JSON válido con el esquema indicado abajo.

TEMA BLINDADO: la ficha trata EXCLUSIVAMENTE sobre "{{topic}}". Si el tema es solo una categoría general, creá UN único caso verosímil y atrapante de traición, abuso laboral/familiar/de pareja y venganza inteligente o karma legal-social al estilo confesión de Reddit (sin incitar jamás a delitos ni violencia física).

REGLAS ESTRICTAS:
1. `exact_period`: marco temporal concreto de la historia (p. ej. "Hace dos años", "Invierno de 2023", "Marzo de 2024").
2. `thumbnail_date_label`: etiqueta ultra corta de 1 a 3 palabras para la miniatura (p. ej. "CONFESIÓN REAL", "KARMA TOTAL", "ACTUALIZACIÓN").
3. `specific_location`: entorno urbano concreto y verosímil (oficina corporativa de noche, departamento en la ciudad, empresa familiar, bufete, pasillos iluminados con luz fría).
4. `verifiable_facts`: entre 5 y 8 hechos internos concretos del conflicto (la traición inicial, las pruebas documentales/correos/contratos, el giro estratégico legal-social y las consecuencias).
5. `period_material_vocabulary`: entre 5 y 10 elementos visuales noir urbano dramático coherentes con el branding del canal (oficinas de noche, sombras marcadas, acentos carmesí y dorado tenue, cartas o sobres sellados, contratos, pasillos vacíos, pantalla de laptop en la oscuridad, reloj de escritorio).
6. `anachronisms_to_avoid`: entre 4 y 8 elementos prohibidos (violencia física, delitos ilegales, venganza criminal, tono de documental histórico en 3.ª persona, relleno artificial o clichés fantásticos).

ESQUEMA JSON:
{
  "exact_period": "string",
  "thumbnail_date_label": "string",
  "specific_location": "string",
  "verifiable_facts": [
    "hecho concreto del conflicto 1",
    "hecho concreto del conflicto 2",
    "hecho concreto del conflicto 3",
    "hecho concreto del conflicto 4",
    "hecho concreto del conflicto 5"
  ],
  "period_material_vocabulary": [
    "elemento visual noir urbano 1",
    "elemento visual noir urbano 2"
  ],
  "anachronisms_to_avoid": [
    "elemento prohibido 1",
    "elemento prohibido 2"
  ]
}
