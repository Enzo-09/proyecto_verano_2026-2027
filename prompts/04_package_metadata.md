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
1. LAS 5 OPCIONES DE TÍTULO (`title` = Opción 1 + exactamente 4 elementos en `title_variants` = Opciones 2 a 5):
   - Deben ser 5 títulos REALES de YouTube orientados a CTR y búsqueda orgánica, NUNCA metadata concatenada.
   - ESTRUCTURA OBLIGATORIA PARA LAS 5 OPCIONES:
     * Opción 1 (`title`, recomendada por defecto): Gancho de curiosidad + sujeto principal claro (MÁXIMO 60 caracteres).
     * Opción 2 (`title_variants[0]`): Enfoque documental/histórico directo con palabra clave principal de búsqueda.
     * Opción 3 (`title_variants[1]`): Enfoque de misterio o pregunta implícita.
     * Opción 4 (`title_variants[2]`): Enfoque atmosférico/narrativo.
     * Opción 5 (`title_variants[3]`): Variante corta de alto impacto (MÁXIMO 45 caracteres).
   - PROHIBICIONES ESTRICTAS EN TODAS LAS OPCIONES:
     * PROHIBIDO empezar títulos con años o números separados por puntos medios (formato prohibido: `<AÑO> · <NÚMERO> · ...` o `<AÑO> · <CIFRA> <PALABRA>`).
     * PROHIBIDO duplicar exactamente el texto de `thumbnail_eyebrow` (el badge de la miniatura).
     * PROHIBIDO títulos genéricos sin el sujeto principal concreto del episodio (formatos prohibidos: `The Echo of <AÑO>`, `Mystery on the High Seas`).
   - En `archive_documentary`:
     * Usá únicamente entidades, cifras, fechas y lugares de la ENTRADA VERIFICADA.
     * PROHIBIDO títulos tipo ensayo académico o enciclopedia con ": Theories and Evidence", ": History and Theories", ": Facts and Theories", ": Mystery Explained", ": Analysis" (ni equivalentes en español como ": Teorías y Evidencias").
     * PROHIBIDO agregar guiones largos con rangos de años innecesarios al final (formato prohibido: `— <AÑO_INICIO>–<AÑO_FIN>` o `— <LUGAR>, <AÑO_INICIO>–<AÑO_FIN>`).
   - En `sleep_history`:
     * Incluí `| Sleep History` de forma consistente al final de LAS 5 OPCIONES (ej. `<sujeto y escena histórica calma> | Sleep History`), respetando la longitud máxima y dejando clara la época/tema histórico.
2. EYEBROW (`thumbnail_eyebrow`):
   - De 2 a 5 palabras MÁXIMO, legible para un humano sin contexto interno.
   - Usá formatos claros de 2 partes como `<MES AÑO> · <LUGAR REAL>` o `<LUGAR REAL> · <AÑO>`, usando la fecha/época EXACTA de la ficha histórica (`{{historical_card_date_label}}`) más un lugar concreto o una cifra CON UNIDAD de la ENTRADA VERIFICADA (formato: `<AÑO> · <CIFRA> <UNIDAD>`).
   - PROHIBIDO números sueltos sin unidad ni contexto (formato prohibido: `<AÑO> · <NÚMERO SUELTO> · <NOMBRE>`). Todo número que no sea un año calendario debe llevar su unidad explícita (ej. `<CIFRA> CREW`, `<CIFRA> MEN`).
   - PROHIBIDO rangos amplios de siglos (formato prohibido: "<AÑO_INICIO> - <AÑO_FIN>").
   - PROHIBIDO usar el eslogan o la descripción del canal, el nombre del canal o etiquetas genéricas de categoría/nicho en lugar de un dato concreto del episodio.
3. HOOK DE MINIATURA (`thumbnail_hook`):
   - De 2 a 4 palabras con impacto.
   - Debe generarse ESTRICTAMENTE a partir de los hechos reales verificados en `fact_sheet` / `verifiable_facts` / `era_and_setting`: usá palabras del hecho central o desenlace real (por ejemplo, si un barco se hundió en tormenta sin enviar señal de socorro, algo fiel como "SANK WITHOUT A TRACE" o "LAST TRANSMISSION").
   - PROHIBIDO inventar causas físicas, climas o escenarios ajenos a los hechos reales (por ejemplo, nunca mencionar hielo, congelamiento o nieve si el caso no involucra hielo/nieve; nunca mencionar fantasmas o maldiciones si no figuran en los hechos).
   - Complementario al título (sin copiarlo entero) y alineado a la tensión/pregunta del título. PROHIBIDO tirar clichés desconectados ("THE HIDDEN ROOM", "WHO IS THERE", "DON'T LOOK", "SECRET DOOR").
4. PROMPT DE FONDO (`thumbnail_bg_prompt`):
   - Escena 16:9 fiel a la época y al entorno real del episodio (ej. bosque/árbol/isla con niebla para una isla boscosa; nunca reutilizar arcos arquitectónicos clásicos en temas naturales o insulares), con el sujeto principal bien iluminado y visible en el 60% DERECHO del encuadre y sombra atmosférica en el 40% izquierdo para que el texto se lea nítido. Sin texto, sin marcas de agua, sin fondos negros vacíos, sin elementos modernos en temas históricos.
5. DESCRIPCIÓN Y CAPÍTULOS:
   - Primeras 2 líneas claras con el gancho real y SEO natural + capítulos limpios a partir de los timestamps + 3 a 5 hashtags relevantes.

Devolvé ÚNICAMENTE JSON válido:
{
  "title": "Opción 1 (máx. 60 caracteres): gancho de curiosidad + sujeto claro",
  "title_variants": [
    "Opción 2: enfoque documental/histórico directo con palabra clave principal",
    "Opción 3: enfoque de misterio o pregunta implícita",
    "Opción 4: enfoque atmosférico/narrativo",
    "Opción 5 (máx. 45 caracteres): variante corta de alto impacto"
  ],
  "thumbnail_eyebrow": "string",
  "thumbnail_hook": "string",
  "thumbnail_anchor_entities": ["al menos 1 sustantivo/entidad real presente en el fact_sheet o título"],
  "thumbnail_bg_prompt": "string",
  "description": "string",
  "tags": ["string"]
}
