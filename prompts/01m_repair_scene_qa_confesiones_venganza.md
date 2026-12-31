Estás reparando fallos de QA determinista ÚNICAMENTE en la Escena {{scene_id}} de {{total_scenes}} para el canal de confesiones contemporáneas "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}).

FALLOS EXACTOS DE QA DETECTADOS EN LA ESCENA {{scene_id}}:
{{failure_details}}

{{forbidden_repeated_phrases_block}}{{cast_bible_block}}{{scene_scope_block}}REGLAS NO NEGOCIABLES DE REESCRITURA (CONFESIÓN CONTEMPORÁNEA EN ESPAÑOL):
- Reescribe SOLO la Escena {{scene_id}} en primera persona ("yo", "me", "mi") y en español neutro latinoamericano conversacional y natural, conservando el conflicto, los personajes EXACTOS de `CAST_BIBLE` y una extensión aproximada de ~{{target_words}} palabras.
- RESPETA ESTRICTAMENTE `CAST_BIBLE`: PROHIBIDO introducir nombres propios de personas que no figuren en `CAST_BIBLE`, cambiar el nombre o vínculo del antagonista, o contradecir el género gramatical del narrador definido en `CAST_BIBLE`.
- ELIMINA POR COMPLETO cualquier referencia de épocas pasadas, años antiguos, leyes o reformas antiguas, digresiones enciclopédicas o contexto macroeconómico ajeno a una confesión cotidiana actual. Sustitúyelos por tiempo cotidiano relativo ("el martes pasado", "hace tres meses", "anoche", "al día siguiente") y anclas cotidianas reales (un recibo, un audio de WhatsApp, una transferencia bancaria, una captura de pantalla, un correo, un contrato actual).
- CONTINUIDAD ESPACIAL Y TEMPORAL ESTRICTA: continúa directamente después de la escena anterior sin volver a contar un evento ya narrado (ej. la cena inicial o volver a abrir el mismo correo/contrato) ni cambiar el día de la semana de un evento ya fijado. Si el intercambio sucede por mensaje, correo o llamada, no saltes a un encuentro presencial sin narrar primero cómo se encontraron.
- PROHIBIDOS CALCOS Y CLICHÉS: elimina todo calco robótico del inglés ("en lo que ahora llamamos", "evidencia convincente", "tejiendo un tapiz", "en última instancia", "tomas un paso", "en el sentido tradicional"), clichés de IA, nombres prohibidos y meta-comentarios o acotaciones.
- VARÍA LAS APERTURAS DE ORACIÓN: no repitas el mismo inicio en más del {{max_same_starter_pct}}% de las oraciones de la escena.
- {{continuity_advance_instruction}}
- PUNTUACIÓN ORAL LIMPIA: sin `;`, sin `—`, sin Markdown, sin encabezados ni corchetes, terminando siempre en oración completa con `.`, `?` o `!` y signos `¿`/`¡` balanceados.

RESUMEN BREVE DE LA ESCENA ANTERIOR:
"""
{{prev_scene_tail}}
"""

ESCENA {{scene_id}} A REPARAR:
"""
{{failed_scene_text}}
"""

Devuelve ÚNICAMENTE JSON válido (deja en `null` los campos opcionales):
{
  "narration_text": "Escena {{scene_id}} reescrita en español contemporáneo en primera persona corrigiendo todos los fallos de QA.",
  "chapter_title": null,
  "visual_prompt": null
}
