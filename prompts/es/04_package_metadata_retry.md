La salida JSON anterior falló la validación determinista de metadatos en español.
Reescribí únicamente los campos inválidos señalados (conservando intactos los campos y títulos válidos) y devuelve un JSON válido en español neutro latinoamericano (cero palabras en inglés en títulos, eyebrow, hook, descripción o tags).

ENTIDADES PERMITIDAS:
{{allowed_entities_block}}

{{invalid_fields_guidance}}
{{partial_title_instructions}}

VIOLACIONES A CORREGIR:
{{violations_block}}

REGLAS OBLIGATORIAS:
- 5 títulos reales de YouTube en español natural sin `·` ni `•`, sin calcos del inglés, sin subtítulos de ensayo ni spoilers del desenlace.
- `thumbnail_eyebrow`: 2 a 5 palabras (ideal 2 a 4) en formato ultracorto `AÑO/ERA · LUGAR` (ej.: `1250 A. C. · GRECIA`, `EDAD DE BRONCE · CHIPRE`). PROHIBIDO usar `BC`/`AD`/`BCE`/`CE` o combinar nombre de era + siglo + a. C./d. C.
- `thumbnail_hook`: ESTRICTAMENTE 2 a 4 palabras de alto impacto en MAYÚSCULAS en español con tildes/`Ñ` correctas (ej.: `TODO COLAPSÓ`, `SIN EXPLICACIÓN`, `EL ÚLTIMO REGISTRO`).
- CERO palabras residuales en inglés en títulos, eyebrow ni hook.
- Devuelve ÚNICAMENTE el JSON completo corregido.
