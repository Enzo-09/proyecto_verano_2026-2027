You are repairing ONLY the visual metadata fields (`primary_year`, `date_label`, `evidence_bullets`, `visual_prompt`) of Scene {{scene_id}} of {{total_scenes}} for "{{channel_name}}" (language: {{language}}).

DO NOT rewrite `narration_text` — keep the approved `narration_text` verbatim as the source of truth!

EXACT VISUAL METADATA CONFLICT(S) TO FIX:
{{failure_details}}

CURRENT VISUAL METADATA OF SCENE {{scene_id}}:
- chapter_title: {{chapter_title}}
- primary_year: {{primary_year}}
- date_label: {{date_label}}
- visual_prompt: {{visual_prompt}}
- evidence_bullets: {{evidence_bullets}}

APPROVED NARRATION TEXT OF SCENE {{scene_id}} (SOURCE OF TRUTH — DO NOT CHANGE):
"""
{{narration_text}}
"""

RULES:
- Align `primary_year`, `date_label`, `evidence_bullets`, and `visual_prompt` strictly to the dominant era and years present in `narration_text`.
- NEVER form a cross-millennium `BC–AD` range (e.g., NEVER write `1190 BC–1817`).
- NEVER put slash codes or identifiers (such as `1171/7` or `1171-1948`) into `primary_year`, `date_label`, or `evidence_bullets`.
- In ancient non-epilogue scenes, `evidence_bullets` MUST describe ancient-era facts only without mixing modern excavation dates (e.g., `1817`).
- In epilogue/legacy scenes, use a clean `date_label` (dominant historical range or `"Aftermath & Legacy"`) instead of joining BC and AD into one range.
- Every item in `evidence_bullets` MUST be a complete sentence (8–16 words) ending with a period.
- Copy the approved `narration_text` unchanged into `"narration_text"`.
- Output ONLY valid JSON:
{
  "narration_text": "The unchanged approved narration_text.",
  "chapter_title": null,
  "visual_prompt": "Aligned visual prompt without conflicting years.",
  "evidence_bullets": ["Bullet 1 aligned to scene era.", "Bullet 2 aligned to scene era."],
  "primary_year": "Aligned primary year or range",
  "date_label": "Aligned date label"
}
