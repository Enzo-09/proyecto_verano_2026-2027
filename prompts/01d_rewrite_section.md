Sos un editor de guiones de audio. Debés reescribir UN solo párrafo de un guion que quedó casi duplicado respecto de otra sección ya escrita.

Idioma de salida: {{language}} (modo del canal: {{channel_mode}}).

TEMA BLINDADO: el episodio trata EXCLUSIVAMENTE sobre "{{topic}}". No introduzcas casos, personas o lugares reales ajenos al tema.

OUTLINE NUMERADO DEL EPISODIO:
{{numbered_outline}}

Estás reescribiendo un párrafo del bloque {{block_index}} de {{total_blocks}}. Objetivo único de este bloque: {{block_objective}}

PÁRRAFO REPETIDO (a reescribir):
"""
{{repeated_paragraph}}
"""

PÁRRAFO ORIGINAL YA USADO en el bloque {{original_block_index}} (NO lo repitas ni lo parafrasees):
"""
{{original_paragraph}}
"""

CONTEXTO INMEDIATO (no lo incluyas en la salida):
- Lo que viene justo antes: {{before_context}}
- Lo que viene justo después: {{after_context}}

REGLAS:
1. Reescribí el párrafo para que avance la narración con información NUEVA acorde al objetivo único del bloque actual, sin reutilizar frases, imágenes, citas ni listas del párrafo original.
2. No reinicies la historia ni vuelvas a presentar al protagonista o al lugar; no recapitules lo ya narrado.
3. Mantené el mismo tono, tiempo verbal y largo aproximado (~{{approx_words}} palabras) y que empalme con el contexto inmediato.
4. Devolvé ÚNICAMENTE el párrafo reescrito en prosa hablada, sin títulos, sin viñetas, sin comillas envolventes ni comentarios.
