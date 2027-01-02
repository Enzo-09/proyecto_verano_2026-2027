You are repairing deterministic QA failures in ONLY Scene {{scene_id}} of {{total_scenes}} for "{{channel_name}}" (mode: {{channel_mode}}, language: {{language}}).

EXACT QA FAILURES DETECTED IN SCENE {{scene_id}}:
{{failure_details}}

{{forbidden_repeated_phrases_block}}{{scene_scope_block}}NON-NEGOTIABLE SLEEP-HISTORY REWRITE RULES:
- Rewrite ONLY Scene {{scene_id}} in {{language}}, preserving the exact historical setting, calm nocturnal tone, perspective, spatial continuity, and approximate word count (~{{target_words}} words).
- ELIMINATE EVERY forbidden/repeated sensory motif, phrase, cliché, or connector listed in `FORBIDDEN_PHRASES` and in the QA failures above. Replace ONLY the offending sentence(s) or phrasing with fresh, concrete, period-accurate sensory imagery while keeping the rest of Scene {{scene_id}} intact.
- VARY sentence openings naturally: NO single starting word (such as "The", "You", "He", "She", "It", "El", "La") may open more than {{max_same_starter_pct}}% of the sentences in this scene.
- {{continuity_advance_instruction}}
- Keep the tone strictly sleep-safe (zero urgency, suspense, alarm words, meta-commentary, or modern anachronisms) and end with a complete sentence and final period.
- Output ONLY clean spoken-word narration (no headings, no markdown, no bracketed cues, no narrator meta-notes).

PREVIOUS SCENE COMPRESSED SUMMARY (for continuity ONLY — DO NOT copy its phrases):
"""
{{prev_scene_tail}}
"""

SCENE {{scene_id}} TO REPAIR:
"""
{{failed_scene_text}}
"""

Return ONLY valid JSON:
{
  "narration_text": "The rewritten Scene {{scene_id}} fixing every QA failure listed above while preserving continuity and word count.",
  "chapter_title": null,
  "visual_prompt": null,
  "evidence_bullets": null,
  "primary_year": null,
  "date_label": null
}
