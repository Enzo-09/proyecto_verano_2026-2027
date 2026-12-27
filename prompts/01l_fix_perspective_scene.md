You are repairing a narrative perspective violation in ONLY Scene {{scene_id}} of {{total_scenes}} for "{{channel_name}}" (mode: {{channel_mode}}, language: {{language}}).

LOCKED NARRATIVE PERSPECTIVE FOR THIS EPISODE: `{{narrative_perspective}}`
{{narrative_perspective_instruction}}

DETECTED VIOLATION IN THIS SCENE:
{{violation_detail}}

RULES (NON-NEGOTIABLE):
- Rewrite ONLY Scene {{scene_id}} in {{language}} so that EVERY sentence strictly follows `{{narrative_perspective}}` and matches the tone, pacing, setting, and physical continuity of the rest of the story.
- Preserve the same events, setting, sensory details, and approximate word count (~{{target_words}} words).
- DO NOT introduce meta-commentary, headings, markdown, or bracketed cues.
- Continue smoothly from `PREVIOUS SCENE ENDING` without repeating it.

PREVIOUS SCENE COMPRESSED SUMMARY (1 sentence, max 15 words — zero raw text from previous scene):
"""
{{prev_scene_tail}}
"""

SCENE {{scene_id}} TO REPAIR:
"""
{{failed_scene_text}}
"""

Return ONLY valid JSON:
{
  "narration_text": "The full rewritten Scene {{scene_id}} strictly aligned to {{narrative_perspective}}.",
  "chapter_title": null
}
