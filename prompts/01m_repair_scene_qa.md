You are repairing deterministic QA failures in ONLY Scene {{scene_id}} of {{total_scenes}} for "{{channel_name}}" (mode: {{channel_mode}}, language: {{language}}).

EXACT QA FAILURES DETECTED IN SCENE {{scene_id}}:
{{failure_details}}

{{forbidden_repeated_phrases_block}}{{scene_scope_block}}NON-NEGOTIABLE REWRITE RULES:
- Rewrite ONLY Scene {{scene_id}} in {{language}}, preserving the exact topic, historical/narrative facts, setting, perspective, tone, and approximate word count (~{{target_words}} words).
- CLOSED TIME WINDOW & ANTI-REWIND: Focus strictly on `THIS SCENE ONLY` and its assigned `time_window` (`assigned_years`). FORBIDDEN to jump forward to future scenes' events (`do_not_cover_yet`) or re-narrate from scratch an event already covered in `ALREADY COVERED` (at most ONE brief transition clause). If a brief 1-sentence background flashback is needed, subordinate it clearly to the scene's present and NEVER let it change `primary_year`, `date_label`, `visual_prompt`, or `evidence_bullets`.
- STRICT VISUAL METADATA SYNC & CLEAN `chapter_title`: When returning `chapter_title`, `primary_year`, `date_label`, `visual_prompt`, or `evidence_bullets`, EVERY field MUST describe EXCLUSIVELY this scene's event and primary date/range (if single-year scene, zero other years in bullets or `visual_prompt`; if a range like `1898–1900`, `date_label` reflects that range; ZERO future spoilers). NEVER form cross-millennium `BC–AD` ranges (e.g., `1190 BC–1817`) and NEVER mix modern excavation dates into ancient non-epilogue `evidence_bullets`; in epilogue scenes (`is_epilogue: true`), use a clean `date_label` (dominant historical range or `"Aftermath & Legacy"`). `chapter_title` MUST be concrete and beat-specific (3–6 words, e.g., `"Master Mariner Certification, 1898"`, `"Stranded on Elephant Island"`) — STRICTLY FORBIDDEN to use `"YYYY Disappearance Investigation"`, `"Events of YYYY"`, or off-genre police/forensic templates on non-disappearance historical topics.
- INTRA-SCENE CHRONOLOGICAL ARITHMETIC & CAUSALITY: Stay focused on this scene's assigned period without bouncing across decades, NEVER use simultaneity connectors ("Simultaneously", "At the same time") between different years, NEVER use `"the subsequent year"` / `"the following year"` unless `new_year == previous_year + 1`, and verify causal direction (who leaves to seek help vs. who returns to rescue).
- VARY sentence openings aggressively: NO single starting word (such as "The", "He", "She", "It", "El", "La", "You") may open more than {{max_same_starter_pct}}% of the sentences in this scene. Mix prepositional phrases, participial openings, sensory/concrete nouns, temporal transitions, and varied clause structures.
- REMOVE every banned cliché, banned LLM name, generic encyclopedic filler paragraph, canned reset opening ("The year was <YEAR>."), anachronistic institution/war claim, and meta-commentary / stage-direction phrase listed in the failures above. Replace them with fresh, concrete, brief-grounded phrasing.
- {{continuity_advance_instruction}}
- STRICT `verified_facts` GROUNDING, SPELLING & COMPLETE ENDING: ONLY cite proper names of people, ships, bays, and exact counts confirmed in `verified_facts` / the brief (never mix crews across different expeditions). When a specific name, bay, or route is unconfirmed, use verifiable general phrasing (`"his companions"`, `"a sheltered bay on South Georgia"`, `"voyages between Britain and South Africa"`) instead of inventing names or wrong geographies. Verify exact spelling of publishers, places, and foreign terms (`"Whitcombe and Tombs"`, never `"Whitcombe and Tombe"`). End the scene with a complete sentence and a final period — FORBIDDEN to cut off enumerations (`"labeled..."`, `"marked..."`).
- Output ONLY clean spoken-word narration (no headings, no markdown, no bracketed cues, no narrator meta-notes).

PREVIOUS SCENE COMPRESSED SUMMARY (max 15 words — ZERO raw text from previous scene):
"""
{{prev_scene_tail}}
"""

SCENE {{scene_id}} TO REPAIR:
"""
{{failed_scene_text}}
"""

Return ONLY valid JSON (set optional fields to `null` unless they need to be corrected to fix the QA failures above):
{
  "narration_text": "The full rewritten Scene {{scene_id}} fixing every QA failure listed above.",
  "chapter_title": null,
  "visual_prompt": null,
  "evidence_bullets": null,
  "primary_year": null,
  "date_label": null
}
