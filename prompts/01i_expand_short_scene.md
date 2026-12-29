You are expanding ONLY Scene {{scene_id}} of {{total_scenes}} ("{{chapter_title}}") for the {{channel_mode}} channel "{{channel_name}}" (language: {{language}}) because this scene came out too short ({{current_words}} words; minimum required: {{min_scene_words}} words; target: {{target_scene_words}} words).

GOAL — TARGETED EXPANSION WITHOUT PADDING OR REPETITION:
- Expand ONLY this single scene from {{current_words}} words to approximately {{target_scene_words}} words (STRICT MINIMUM: {{min_scene_words}} words), written in {{language}}.
- Keep the existing core content and chronological position of this scene intact, and deepen it with concrete, verifiable historical detail, geographical/archival context, physical evidence descriptions, or documented investigation steps drawn strictly from `FACT SHEET` and `LOCKED STORY BIBLE`.
- NEVER pad with vague filler, generic encyclopedic textbook paragraphs (e.g., "Radio transmissions were critical for maritime safety...", "The timing is significant, Europe was embroiled in World War II..."), rhetorical questions, melodrama, awkward prop/tool/clothing list dumps (e.g., "built wooden planks and iron tools and wore European clothing"), or AI clichés ("riddle wrapped in a mystery", "haunting reminder", "continues to intrigue scholars and enthusiasts alike", "fraught with danger", "stood as a testament", "unexplained disappearance" repeated more than once, "remains a mystery to this day", "shrouded in mystery", "etched in history", "that fateful day", "tapestry", "testament to", "delve").
- If Scene {{scene_id}} is NOT the final scene ({{scene_id}} < {{total_scenes}}), end with a subtle narrative bridge into the next beat, NOT a closing summary, and STRICTLY FORBID wrap-up or conclusion clichés ("remains a mystery", "vanished without a trace", "lasting enigma", "in the annals of history", "enduring mystery", "unsolved to this day"). If Scene 1 (Hook), open directly in the anomaly/core mystery without explaining newspaper historiography or editorial chronology, and NEVER summarize the full story, reveal the ending, or write conclusion clichés. If Scene 2+, NEVER use canned reset openings like "The year was <YEAR>." or reintroduce entities already defined in Scene 1.
- Keep timeline chronology strictly consistent and stay focused on THIS SCENE ONLY's assigned period/block: NEVER bounce chaotically across 3–4 decades in a non-final scene (only the final closing/legacy scene may synthesize the full arc), STRICTLY FORBID simultaneity connectors (`"Simultaneously"`, `"At the same time"`) between events from different years, NEVER invent unverified employers, institutions, or anachronistic geopolitical/wartime context absent from the brief, and NEVER fabricate direct historical quotes or contradictory character fates.
- NEVER repeat, re-introduce, or re-explain facts, dates, witnesses, quotes, or phrasing already covered in `ALREADY COVERED IN OTHER SCENES`. If you must reference an earlier fact purely as a transition, do so in AT MOST ONE brief clause without re-defining entities or re-telling the event.
- STRICT OPENING UNIQUENESS RULE: NEVER copy or paraphrase the opening sentence of any other scene listed in `OTHER SCENES ALREADY COVERED`. Keep this scene's own distinct opening sentence.
- Maintain strict continuity with `PREVIOUS SCENE TAIL` and do not contradict or preempt `NEXT SCENE OPENING`.
- STRICT NO-META-TEXT RULE: NEVER include meta-commentary or scene summaries inside `narration_text` ("This scene...", "In this chapter...", "Setting the stage...", "In this section...", "introduces the...").
- STRICT HISTORICAL PRECISION, PROPER NOUNS & SPELLING RULE: NEVER invent witnesses, detectives, or quotes not confirmed in the case brief/source. If a detail or name is uncertain, use a generic verifiable description (e.g., `"a local couple"`, `"investigating detectives"`, `"early 12th century"`, `"a successor ruler"`) instead of inventing names or dates. Double-check exact spelling of publishers, places, and foreign terms (e.g., avoid errors like `"Whitcombe and Tombe"` instead of `"Whitcombe and Tombs"`).
- COMPLETE BLOCK ENDING RULE: End this scene with a complete sentence and a final period — FORBIDDEN to cut off enumerations or leave trailing fragments (e.g., `"labeled..."`, `"marked..."`).
- Keep objective 3rd-person documentary prose (NO 2nd-person pronouns like "you"/"your", NO Markdown headings, NO chapter/scene numbering, NO bracketed stage directions, NO abbreviated titles with periods like "Dr."/"Mr."/"St.").
- Use EXCLUSIVELY the exact dates, locations, and entities in `LOCKED STORY BIBLE` and `FACT SHEET`; never invent witnesses, addresses, or unrelated cases.

TOPIC: "{{topic}}"

LOCKED STORY BIBLE (SINGLE SOURCE OF TRUTH):
{{story_bible_json}}

VERIFIED FACT SHEET:
{{fact_sheet_json}}

HISTORICAL CARD:
{{historical_card_json}}

THIS SCENE ONLY (must cover — stay strictly within this scene's assigned facts and time window):
{{this_scene_only_block}}

ALREADY COVERED IN OTHER SCENES (DO NOT RE-INTRODUCE OR RE-EXPLAIN):
{{already_covered_summary}}

PREVIOUS SCENE COMPRESSED SUMMARY (1 sentence, max 15 words — zero raw text from previous scene):
"""
{{prev_scene_tail}}
"""

NEXT SCENE OPENING (do not contradict or repeat it):
"""
{{next_scene_opening}}
"""

CURRENT SHORT SCENE TEXT ({{current_words}} words — expand to {{target_scene_words}} words, minimum {{min_scene_words}} words):
"""
{{current_scene_text}}
"""

Return ONLY valid JSON:
{
  "narration_text": "expanded spoken narration for this single scene with at least {{min_scene_words}} words"
}
