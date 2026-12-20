Sos un estratega de packaging de YouTube generando metadatos para UN video específico del canal "{{channel_name}}" (modo: {{channel_mode}}).
Escribí todos los textos finales (título, eyebrow, hook, descripción y tags) en el idioma: {{language}}.
El campo `thumbnail_bg_prompt` escribilo en inglés técnico claro para generadores de imagen.

ENTRADA VERIFICADA (usá SOLO esto; prohibido inventar tropos de terror o sci-fi ajenos al tema y prohibido mencionar casos, personas, lugares o eventos reales que no figuren en esta entrada):
- Enfoque central: {{core_angle}}
- Época y escenario: {{era_and_setting}}
- Fecha exacta para miniatura (ficha histórica): {{historical_card_date_label}} (período: {{historical_card_period}}, lugar: {{historical_card_location}})
- Entidades verificadas: {{entities_list}}
- Fechas clave: {{key_dates_list}}
- Resumen de escaleta y gancho inicial: {{outline_and_hook_summary}}

REGLAS CRÍTICAS:
1. TÍTULO (`title` + 2 `title_variants`):
   - Máximo 65 caracteres idealmente para no cortarse en celular.
   - En `archive_documentary`:
     - Generá opciones con TENSIÓN NARRATIVA o una PREGUNTA CONCRETA alineada al texto corto de la miniatura (`thumbnail_hook`). Usá únicamente entidades, cifras, fechas y lugares de la ENTRADA VERIFICADA (formatos posibles: pregunta con una cifra real del `fact_sheet`; afirmación con fecha exacta + desenlace; pregunta sobre el hecho central de `core_angle`).
     - PROHIBIDO títulos tipo ensayo académico o enciclopedia con ": Theories and Evidence", ": History and Theories", ": Facts and Theories", ": Mystery Explained", ": Analysis" (ni equivalentes en español como ": Teorías y Evidencias").
   - En `sleep_history`: dejá clara la época/tema histórico y el propósito de calma/sueño (formato: "<momento cotidiano de la época y lugar de la ENTRADA VERIFICADA> | Sleep History") en vez de títulos vagos o genéricos.
2. EYEBROW (`thumbnail_eyebrow`):
   - De 2 a 5 palabras MÁXIMO.
   - Debe usar la fecha/época EXACTA de la ficha histórica (`{{historical_card_date_label}}`) más una cifra o lugar concreto tomados de la ENTRADA VERIFICADA (formato: "<FECHA EXACTA> · <CIFRA O LUGAR REAL>"). PROHIBIDO rangos amplios de siglos (formato prohibido: "<AÑO_INICIO> - <AÑO_FIN>").
   - PROHIBIDO usar el eslogan o la descripción del canal, el nombre del canal o etiquetas genéricas de categoría/nicho en lugar de un dato concreto del episodio.
3. HOOK DE MINIATURA (`thumbnail_hook`):
   - De 2 a 4 palabras con impacto.
   - Debe generarse ESTRICTAMENTE a partir de los hechos reales verificados en `fact_sheet` / `verifiable_facts` / `era_and_setting`: usá palabras del hecho central o desenlace real (por ejemplo, si un barco se hundió en tormenta sin enviar señal de socorro, algo fiel como "SANK WITHOUT A TRACE" o "LAST TRANSMISSION").
   - PROHIBIDO inventar causas físicas, climas o escenarios ajenos a los hechos reales (por ejemplo, nunca mencionar hielo, congelamiento o nieve si el caso no involucra hielo/nieve; nunca mencionar fantasmas o maldiciones si no figuran en los hechos).
   - Complementario al título (sin copiarlo entero) y alineado a la tensión/pregunta del título. PROHIBIDO tirar clichés desconectados ("THE HIDDEN ROOM", "WHO IS THERE", "DON'T LOOK", "SECRET DOOR").
4. PROMPT DE FONDO (`thumbnail_bg_prompt`):
   - Escena 16:9 fiel a la época, con el sujeto principal bien iluminado y visible en el 60% DERECHO del encuadre y sombra atmosférica en el 40% izquierdo para que el texto se lea nítido. Sin texto, sin marcas de agua, sin fondos negros vacíos, sin elementos modernos en temas históricos.
5. DESCRIPCIÓN Y CAPÍTULOS:
   - Primeras 2 líneas claras con el gancho real y SEO natural + capítulos limpios a partir de los timestamps + 3 a 5 hashtags relevantes.

Devolvé ÚNICAMENTE JSON válido:
{
  "title": "string",
  "title_variants": ["string", "string"],
  "thumbnail_eyebrow": "string",
  "thumbnail_hook": "string",
  "thumbnail_anchor_entities": ["al menos 1 sustantivo/entidad real presente en el fact_sheet o título"],
  "thumbnail_bg_prompt": "string",
  "description": "string",
  "tags": ["string"]
}
