Genera una ficha de continuidad estricta (`CastBible`) en JSON compacto (< 15 líneas) para un episodio contemporáneo del canal "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}, español latino neutro natural).

TEMA DE LA CONFESIÓN: "{{topic}}"
ESCENARIO Y CONFLICTO DEL OUTLINE: "{{era_and_setting}}" — {{core_angle}}
PERSONAJES DEL OUTLINE (nombres ya fijados):
{{outline_characters}}
PROTAGONISTA Y ANTAGONISTA YA DEFINIDOS (cópialos sin cambiarlos): {{confession_leads}}
BLOQUES PLANIFICADOS ({{total_blocks}} escenas):
{{blocks_summary}}

REGLAS OBLIGATORIAS DE LA FICHA (`CastBible`):
1. Copia `protagonist_name`, `protagonist_gender` y `antagonist_gender` de la línea anterior. `narrator_gender` es `"female"` si `protagonist_gender` es `"F"` y `"male"` si es `"M"`. Define su rol exacto con edad y profesión concreta (`narrator_role`, ej. `"<profesión> de <edad> años, titular de la propiedad"`).
2. Define UN ÚNICO antagonista principal con un solo vínculo fijo con quien narra (`antagonist_name` + `antagonist_relation`). Usa EXACTAMENTE los nombres de PERSONAJES DEL OUTLINE: PROHIBIDO cambiarlos o agregar otro nombre para el mismo personaje. Solo si el outline no nombra a alguien imprescindible, elige uno libre de estos: {{suggested_names}}. ESTRICTAMENTE PROHIBIDO usar: {{banned_names}}.
3. Lista como máximo 2 a 4 personajes secundarios fijos en `supporting_characters` (solo los estrictamente necesarios para la historia, con nombre y rol breve respecto de quien narra, ej. `"<nombre> (mi hermano menor)"`, `"<nombre> (abogada de familia)"`). Si la trama incluye un amante o cómplice, decláralo aquí con nombre propio y su vínculo (ej. `"<nombre> (amante de <antagonista>)"`); NUNCA le pongas el nombre de un familiar o amigo ya declarado.
4. En `core_asset_or_conflict`, deja 100% explícito el rubro concreto, montos/propiedad en disputa, quién es el dueño/titular/pagador exacto y la **LÍNEA CAUSAL ESTRICTA DE OBJETOS Y DOCUMENTOS** (quién firma, paga, guarda o entrega cada contrato, escritura, transferencia o mensaje) para evitar contradicciones entre escenas.
5. En `scene_beats`, escribe un resumen causal de 1 línea por cada bloque (del 1 al {{total_blocks}} en orden estrictamente cronológico, indicando el marcador temporal exacto de cada bloque y las 2 pistas de foreshadowing que se plantan en el Bloque 3 y se cobran en el Bloque 4). CADA bloque DEBE tener un objetivo narrativo distinto y estrictamente progresivo; PROHIBIDO que dos bloques repitan la misma cena, vuelvan a abrir el mismo correo o contradigan el día de la semana/marcador temporal fijado.
6. En `entities`, arma la TABLA DE ENTIDADES: una fila por cada persona o empresa con nombre propio, con UN SOLO `role`: `protagonista` (quien narra), `antagonista`, `empleador` (empresa donde trabaja quien narra), `cliente` (cada cliente o contrato, con su nombre definitivo) o `tercero` (los demás). Los roles son EXCLUYENTES: la empresa del jefe es `empleador` y NUNCA aparece como `cliente`. Si la trama habla de un número de clientes, nombra exactamente esa cantidad. Cada empresa lleva un nombre propio verosímil en español, con apellido o marca y su rubro, porque se lee en voz alta: PROHIBIDO "Cliente 1", "Empresa Contable" o cualquier nombre que empiece con "Cliente". Omite los roles que la historia no usa.
7. Todo ocurre en el presente cotidiano: CERO años pasados, CERO referencias históricas.

Devuelve ÚNICAMENTE JSON válido:
{
  "protagonist_name": "nombre de quien narra",
  "protagonist_gender": "F | M",
  "narrator_gender": "female | male",
  "narrator_role": "edad, profesión específica y rol exacto del narrador",
  "antagonist_name": "Nombre Hispano Natural",
  "antagonist_gender": "F | M",
  "antagonist_relation": "vínculo único",
  "supporting_characters": ["Nombre (rol breve)"],
  "core_asset_or_conflict": "rubro, monto/propiedad exacta, titular/pagador y línea causal de pruebas",
  "entities": [{"name": "<empresa del jefe>", "role": "empleador"}, {"name": "<otra empresa>", "role": "cliente"}],
  "scene_beats": ["Bloque 1 (Día 1): ...", "Bloque 2 (Contexto): ..."]
}
