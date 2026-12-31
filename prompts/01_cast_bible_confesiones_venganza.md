Genera una ficha de continuidad estricta (`CastBible`) en JSON compacto (< 15 líneas) para un episodio contemporáneo del canal "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}, español neutro latinoamericano).

TEMA DE LA CONFESIÓN: "{{topic}}"
ESCENARIO Y CONFLICTO DEL OUTLINE: "{{era_and_setting}}" — {{core_angle}}
BLOQUES PLANIFICADOS ({{total_blocks}} escenas):
{{blocks_summary}}

REGLAS OBLIGATORIAS DE LA FICHA (`CastBible`):
1. Define un único género fijo para el narrador (`"male"` o `"female"`) y su rol exacto (`narrator_role`, ej. `"propietario del departamento"`, `"diseñadora freelance"`).
2. Define UN ÚNICO antagonista principal con un solo nombre propio cotidiano y un solo vínculo fijo (`antagonist_name` + `antagonist_relation`, ej. `"Sofía"` / `"cuñada"`). Prohibido usar nombres cliché de IA (Vance, Thorne, Elena Vasquez, Valeria, etc.).
3. Lista como máximo 2 a 3 personajes secundarios fijos en `supporting_characters` (solo los estrictamente necesarios para la historia, con nombre cotidiano y rol breve, ej. `"Carlos (mi hermano)"`, `"Laura (abogada)"`).
4. En `core_asset_or_conflict`, deja 100% explícito quién es el dueño, inquilino, titular o pagador del bien/dinero en disputa y la **LÍNEA CAUSAL ESTRICTA DE OBJETOS** (quién envía, arma o entrega cada objeto/paquete/mensaje y quién lo recibe, y por qué ocurre cada consecuencia) para evitar contradicciones entre escenas (ej. nunca decir en Escena 1 que el narrador *recibió* un paquete y en Escena 3 que el narrador *armó y envió* esa misma caja).
5. En `scene_beats`, escribe un resumen causal de 1 línea por cada escena (en orden causal del 1 al {{total_blocks}}, indicando explícitamente quién ejecuta cada acción sobre cada objeto y qué consecuencia provoca) sin incluir fechas históricas, siglos ni leyes antiguas. CADA escena DEBE tener un objetivo narrativo distinto y estrictamente progresivo (ej. Escena 1: cena y humillación -> Escena 2: descubrimiento o plan al día siguiente -> Escena 3: reunión de pruebas; PROHIBIDO que dos escenas cuenten el mismo evento, repitan la misma cena o vuelvan a abrir el mismo correo/contrato).
6. Todo ocurre en el presente cotidiano: CERO años pasados, CERO referencias históricas. Si mencionas un día de la semana para el evento disparador, mantenlo idéntico en todo el episodio.

Devuelve ÚNICAMENTE JSON válido:
{
  "narrator_gender": "male",
  "narrator_role": "rol exacto del narrador",
  "antagonist_name": "Nombre",
  "antagonist_relation": "vínculo único",
  "supporting_characters": ["Nombre (rol breve)"],
  "core_asset_or_conflict": "quién es dueño/inquilino/pagador exacto y cuál es el conflicto",
  "scene_beats": ["Escena 1: ...", "Escena 2: ..."]
}
