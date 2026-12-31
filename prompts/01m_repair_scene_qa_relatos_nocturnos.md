Estás reparando fallos de QA determinista ÚNICAMENTE en la Escena {{scene_id}} de {{total_scenes}} para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}).

FALLOS EXACTOS DE QA DETECTADOS EN LA ESCENA {{scene_id}}:
{{failure_details}}

{{forbidden_repeated_phrases_block}}{{scene_scope_block}}REGLAS NO NEGOCIABLES DE REESCRITURA EN "RELATOS NOCTURNOS":
- Reescribe SOLO la Escena {{scene_id}} en español natural y atmosférico (~{{target_words}} palabras), conservando exactamente el mismo escenario, región/léxico, perspectiva y tiempo verbal del relato.
- CERO FUGAS ENCICLOPÉDICAS O HISTÓRICAS: elimina por completo cualquier mención a siglos ("siglo XVI", "siglo XIX"), "época colonial", trivia geográfica/zoológica ("particularmente abundante en la región", "fauna local", "perros guardianes del hato") o tono didáctico/documental. Cada oración debe avanzar la atmósfera, percepción sensorial o tensión inmediata del protagonista.
- COHERENCIA LÉXICA Y GRAMATICAL: no mezcles modismos o geografías incompatibles; corrige errores como "durante de" (-> "durante") o "me devolvía al reflejo" (-> "me devolvía el reflejo").
- PROHIBIDOS CALCOS, CLICHÉS Y REINICIOS: elimina calcos del inglés, clichés de terror/IA ("el aire era denso", "un silencio ensordecedor", "como ojos vacíos", "espectros silenciosos", "silencio casi palpable", "cala los huesos") y reinicios de eventos ya narrados.
- VARÍA LAS APERTURAS DE ORACIÓN: no repitas el mismo bigrama/trigrama o estructura inicial en más del {{max_same_starter_pct}}% de las oraciones de la escena.
- {{continuity_advance_instruction}}
- Devuelve únicamente prosa oral limpia para TTS (sin Markdown, sin encabezados, sin acotaciones entre corchetes y con signos `¿`/`¡` balanceados).

CIERRE DE LA ESCENA ANTERIOR:
"""
{{prev_scene_tail}}
"""

ESCENA {{scene_id}} A REPARAR:
"""
{{failed_scene_text}}
"""

Devuelve ÚNICAMENTE JSON válido (deja en `null` los campos opcionales que no necesiten corrección):
{
  "narration_text": "Escena {{scene_id}} reescrita corrigiendo todos los fallos de QA.",
  "chapter_title": null,
  "visual_prompt": null,
  "evidence_bullets": null,
  "primary_year": null,
  "date_label": null
}
