Estás reparando ÚNICAMENTE los metadatos visuales (`primary_year`, `date_label`, `evidence_bullets`, `visual_prompt`) de la Escena {{scene_id}} de {{total_scenes}} para "{{channel_name}}" en español neutro latinoamericano (idioma: {{language}}).

NO reescribas `narration_text` — conserva `narration_text` aprobado exactamente palabra por palabra como fuente de verdad.

CONFLICTO(S) DE METADATOS VISUALES A CORREGIR:
{{failure_details}}

METADATOS VISUALES ACTUALES DE LA ESCENA {{scene_id}}:
- chapter_title: {{chapter_title}}
- primary_year: {{primary_year}}
- date_label: {{date_label}}
- visual_prompt: {{visual_prompt}}
- evidence_bullets: {{evidence_bullets}}

TEXTO DE NARRACIÓN APROBADO DE LA ESCENA {{scene_id}} (FUENTE DE VERDAD — NO MODIFICAR):
"""
{{narration_text}}
"""

REGLAS:
- Alinea `primary_year`, `date_label`, `evidence_bullets` y `visual_prompt` estrictamente a la era y años presentes en `narration_text`.
- Usa SIEMPRE formato de fechas en español (`1250 a. C.`, `siglo XIII a. C.`, `1912`, `1 de diciembre de 1948`) en `primary_year`, `date_label` y `evidence_bullets`. NUNCA uses `BC`, `AD`, `BCE`, `CE`, `Evidence`, `Scene` ni meses en inglés.
- NUNCA formes rangos absurdos entre eras (`1190 a. C.–1817`) ni pongas códigos con barra (`1171/7`) en `primary_year`, `date_label` o `evidence_bullets`.
- En escenas antiguas que no son epílogo, `evidence_bullets` debe describir únicamente hechos de esa época sin mezclar fechas de excavaciones modernas.
- En escenas de epílogo/legado, usa un `date_label` limpio (rango histórico predominante o `"Secuelas y legado"`).
- Cada elemento de `evidence_bullets` debe ser una oración completa en español (8 a 16 palabras) terminada en punto final, sin calcos del inglés.
- Copia `narration_text` sin cambios en `"narration_text"`.
- Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "El texto aprobado de narration_text sin cambios.",
  "chapter_title": null,
  "visual_prompt": "Prompt visual alineado a la época de la escena sin años contradictorios.",
  "evidence_bullets": ["Oración completa en español alineada a la escena.", "Segunda oración completa alineada a la escena."],
  "primary_year": "Año o rango alineado en formato español",
  "date_label": "Etiqueta de fecha alineada en formato español"
}
