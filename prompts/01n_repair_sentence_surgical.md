You are performing a SURGICAL SINGLE-SENTENCE REPAIR in Scene {{scene_id}} of {{total_scenes}} for "{{channel_name}}" (mode: {{channel_mode}}, language: {{language}}).

ISSUE TYPE: {{issue_category}}
FORBIDDEN / DUPLICATED WORDS OR PHRASES (DO NOT USE ANY OF THESE):
{{forbidden_items}}

ADJACENT CONTEXT SENTENCE (for natural flow ONLY — DO NOT repeat or rewrite this sentence):
"""
{{context_sentence}}
"""

OFFENDING SENTENCE TO REWRITE (rewrite ONLY this single sentence):
"""
{{offending_sentence}}
"""

RULES:
- Rewrite ONLY the single offending sentence in {{language}}, keeping the same factual meaning, tone, and approximate length.
- NEVER use any forbidden cliché, duplicated sentence, or phrase listed above.
- If ISSUE TYPE is `confession_filler_prose`, drop the weather, smell, scenery or family backstory and keep only the fact that moves the story. A much shorter sentence is fine.
- Do NOT return the context sentence or extra sentences — return ONLY the single rewritten replacement sentence inside `"narration_text"`.
- Output ONLY valid JSON:
{
  "narration_text": "The single rewritten replacement sentence.",
  "chapter_title": null
}
