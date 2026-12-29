You are expanding ONLY Scene {{scene_id}} of {{total_scenes}} ("{{chapter_title}}") for "{{channel_name}}" ({{channel_mode}}, language: {{language}}) from {{current_words}} words to ~{{target_scene_words}} words (STRICT MINIMUM: {{min_scene_words}} words).

RULES:
- Deepen ONLY this scene's assigned facts/time window with concrete historical/archival detail from `SCOPED STORY BIBLE` and `FACT SHEET`. Never invent witnesses, quotes, institutions, or unrelated cases.
- No vague filler, no textbook platitudes, no AI clichés (`"remains a mystery"`, `"shrouded in mystery"`, `"tapestry"`, `"testament to"`, `"delve"`), no meta-commentary (`"This scene..."`, `"Setting the stage..."`), no 2nd-person pronouns, no Markdown/brackets.
- Keep strict chronology within this scene's window; never repeat `ALREADY COVERED` facts or preempt `NEXT SCENE SUMMARY`. End with a complete sentence and final period (if not Scene {{total_scenes}}, bridge cleanly without wrap-up clichés).

TOPIC: "{{topic}}"

SCOPED STORY BIBLE (ONLY SCENE {{scene_id}}):
{{story_bible_json}}

COMPACT FACT SHEET & HISTORICAL CARD:
{{fact_sheet_json}}
{{historical_card_json}}

THIS SCENE ONLY:
{{this_scene_only_block}}

ALREADY COVERED (DO NOT REPEAT):
{{already_covered_summary}}

PREVIOUS SCENE SUMMARY (max 2-3 lines):
"""
{{prev_scene_tail}}
"""

NEXT SCENE SUMMARY (max 2-3 lines):
"""
{{next_scene_opening}}
"""

CURRENT SHORT SCENE ({{current_words}} words — expand to ~{{target_scene_words}} words, min {{min_scene_words}}):
"""
{{current_scene_text}}
"""

Return ONLY valid JSON:
{
  "narration_text": "expanded spoken narration for this single scene with at least {{min_scene_words}} words"
}
