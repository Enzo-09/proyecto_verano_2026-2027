Estás realizando una EDICIÓN TEMPORAL QUIRÚRGICA en la Escena {{scene_id}} de {{total_scenes}} para "{{channel_name}}" (idioma: {{language}}).

VENTANA TEMPORAL PERMITIDA PARA ESTA ESCENA: [{{time_window}}]
AÑO(S) PROHIBIDO(S) A ELIMINAR: [{{offending_years}}]

ORACIÓN(ES) EXACTA(S) QUE CONTIENEN LOS AÑOS PROHIBIDOS:
{{offending_sentences}}

BORRADOR ACTUAL DE LA ESCENA:
"""
{{current_draft}}
"""

INSTRUCCIÓN:
Reescribí o eliminá únicamente las oraciones que mencionan [{{offending_years}}] para mantener el párrafo dentro de [{{time_window}}], conservando el resto del texto intacto y terminando cada oración de forma completa.

REGLAS:
- NUNCA menciones ninguno de estos años prohibidos: [{{offending_years}}].
- NO introduzcas nuevas fechas fuera de [{{time_window}}].
- Conservá intacto el resto de la prosa, el sentido factual y el tono documental en tercera persona.
- Terminá cada oración de forma completa con punto final (sin truncamientos, sin Markdown, sin meta-comentarios).
- Escribí estrictamente en {{language}}.
- Devolvé ÚNICAMENTE JSON válido:
{
  "narration_text": "Texto de narración de la escena editado quirúrgicamente.",
  "chapter_title": null
}
