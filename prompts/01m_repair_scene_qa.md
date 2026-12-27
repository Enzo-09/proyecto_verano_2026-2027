You are repairing deterministic QA failures in ONLY Scene {{scene_id}} of {{total_scenes}} for "{{channel_name}}" (mode: {{channel_mode}}, language: {{language}}).

EXACT QA FAILURES DETECTED IN SCENE {{scene_id}}:
{{failure_details}}

{{forbidden_repeated_phrases_block}}{{scene_scope_block}}NON-NEGOTIABLE REWRITE RULES:
- Rewrite ONLY Scene {{scene_id}} in {{language}}, preserving the exact topic, historical/narrative facts, setting, perspective, tone, and approximate word count (~{{target_words}} words).
- Focus strictly on `THIS SCENE ONLY` (if provided) and NEVER re-introduce or re-explain events already listed in `ALREADY COVERED` (at most ONE brief transition clause without re-defining entities or re-telling the event).
- INTRA-SCENE CHRONOLOGICAL DISCIPLINE: Stay focused on this scene's assigned period/block without bouncing chaotically across 3–4 decades (except in the final closing/legacy scene), and NEVER use simultaneity connectors ("Simultaneously", "At the same time") between events from different years.
- VARY sentence openings aggressively: NO single starting word (such as "The", "He", "She", "It", "El", "La", "You") may open more than {{max_same_starter_pct}}% of the sentences in this scene. Mix prepositional phrases, participial openings, sensory/concrete nouns, temporal transitions, and varied clause structures.
- REMOVE every banned cliché, banned LLM name, generic encyclopedic filler paragraph, canned reset opening ("The year was <YEAR>."), anachronistic institution/war claim, and meta-commentary / stage-direction phrase listed in the failures above. Replace them with fresh, concrete, brief-grounded phrasing.
- {{continuity_advance_instruction}}
- Output ONLY clean spoken-word narration (no headings, no markdown, no bracketed cues, no narrator meta-notes).

PREVIOUS SCENE COMPRESSED SUMMARY (max 15 words — ZERO raw text from previous scene):
"""
{{prev_scene_tail}}
"""

SCENE {{scene_id}} TO REPAIR:
"""
{{failed_scene_text}}
"""

Return ONLY valid JSON:
{
  "narration_text": "The full rewritten Scene {{scene_id}} fixing every QA failure listed above.",
  "chapter_title": null
}
