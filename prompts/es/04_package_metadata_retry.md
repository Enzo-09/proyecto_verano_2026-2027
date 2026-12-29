La salida JSON anterior falló la validación determinista de metadatos en español.
Reescribí únicamente los campos inválidos señalados (conservando intactos los campos y títulos válidos) y devuelve un JSON válido en español neutro latinoamericano (cero palabras en inglés en títulos, eyebrow, hook, descripción o tags).

ENTIDADES PERMITIDAS:
{{allowed_entities_block}}

{{invalid_fields_guidance}}
{{partial_title_instructions}}

VIOLACIONES A CORREGIR:
{{violations_block}}

REGLAS OBLIGATORIAS:
- 5 títulos reales en español sin `·` ni `•`, sin subtítulos de ensayo ni spoilers del desenlace.
- `thumbnail_eyebrow`: 2 a 4 palabras (máximo absoluto 5) en formato ultracorto `AÑO/ERA · LUGAR` (ej.: `1250 a. C. · EGEO`, `EDAD DE BRONCE · CHIPRE`). PROHIBIDO combinar nombre de era + siglo + a. C./d. C.
- `thumbnail_hook`: ESTRICTAMENTE 2 a 4 palabras en MAYÚSCULAS en español.
- Devuelve ÚNICAMENTE el JSON completo corregido.
