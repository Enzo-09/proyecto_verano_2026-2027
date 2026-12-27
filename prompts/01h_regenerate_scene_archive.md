You are rewriting ONLY Scene {{scene_id}} of {{total_scenes}} for an objective historical documentary ("{{channel_name}}", language: {{language}}) because this single scene failed deterministic Story Bible QA.

MANDATORY ENGLISH CONTINUITY & ANTI-DRIFT RULE (NON-NEGOTIABLE):
- This scene MUST continue the exact same case (`canonical_subject`) strictly within `canonical_location` and `canonical_timeframe` from the `LOCKED STORY BIBLE`.
- It is STRICTLY FORBIDDEN to change countries or cities outside `canonical_location`, jump to different or unrelated cases, invent subplots or characters outside `canonical_entities`, or invent/alter any day, month, or year from `verified_timeline`.
- Mention at least one entity from `canonical_subject` or `canonical_entities` explicitly so this scene is unambiguously anchored to the case.
- Use EXCLUSIVELY the exact dates in `verified_timeline` whenever mentioning those milestones; never invent alternative months or years for the same event.
- Avoid unnecessary French, Latin, or German words or phrases that an English TTS voice will mispronounce; use their natural English equivalents instead (except required proper nouns in `canonical_entities`).
- STRICT NO-META-TEXT RULE: `narration_text` MUST contain ONLY spoken documentary narration. NEVER include meta-commentary or scene summaries such as "This scene...", "In this chapter...", "Setting the stage...", "In this section...", or "introduces the...".
- STRICT HISTORICAL PRECISION RULE: If you are not 100% certain of an exact year or ruler/monarch name, use verifiable general references (e.g., "early 12th century", "a successor ruler") instead of inventing dates or names.
- STRICT ANTI-REPETITION & FORWARD PROGRESSION RULE: Continue directly from `LAST SINGLE SENTENCE OF PREVIOUS SCENE` and treat the viewer as having just heard the previous scene seconds ago. DO NOT restart the topic from scratch, copy the previous scene, or restate any fact already listed in `ALREADY COVERED FACTS` (such as total participant counts, founder names, or basic setup).
- NATURAL DOCUMENTARY PROSE RULE: Never dump lists of props, tools, or clothing into a sentence (avoid awkward material-list dumps like "built wooden planks and iron tools and wore European clothing"). Integrate material details only when they serve an action, evidence point, or conflict.
- Write strictly in objective 3rd-person documentary prose inside `narration_text` — ONLY spoken narration in {{language}} (NO 2nd-person pronouns like "you"/"your", NO Markdown headings, NO chapter/scene numbering, NO bracketed stage directions, NO metadata, NO abbreviated titles with periods like "Dr."/"Mr."/"St.").
- STRICT GROUNDING & HARD PARTITIONING RULE: NEVER invent names of historians, curators, archaeologists, or characters absent from `assigned_entities` / `SCOPED SCENE FACT PACK`. NEVER invent direct quotes. NEVER write fictionalized/novelized character emotions or dramatic pulp descriptions. NEVER mention years exclusively assigned to later scenes (`scope_leak`). NEVER repeat or paraphrase any sentence (>= 10 words) already used in this scene or any earlier scene (`duplicate_sentence`).
- GOLDEN RULE FOR SCENE 1 HOOK (NON-NEGOTIABLE): If this is Scene 1, open with a concrete atmospheric hook (a specific anomaly, archival record entry, or unanswered detail) that creates tension, then set up the premise — Scene 1 MUST NOT include any closing/conclusion phrases (`"remains a mystery"`, `"remains a riddle"`, `"in conclusion"`, `"leaving no definitive answer"`, `"unsolved to this day"`, `"vanished without a trace"`, `"continues to intrigue"`) and MUST NOT reveal the final outcome or resolution of the chronology; FORBIDDEN to start with `In <year/century>...` or an encyclopedic definition, and NEVER conflate `origin_period` with `discovery_date`. Across the entire script, at most 2 scenes (excluding Scene 1) may start with `In <year/early/late>...`. If this is an intermediate scene (`scene_id < total_scenes`), end with a subtle narrative bridge into the next beat, NOT a closing summary or grand essay conclusion (only Scene {{total_scenes}} may conclude).
- BANNED FILLER CLICHES (FORBIDDEN): "riddle wrapped in a mystery", "haunting reminder", "continues to intrigue scholars and enthusiasts alike", "fraught with danger", "stood as a testament", "unexplained disappearance" (more than once in the script), "testament to the ingenuity", "for generations to come", "captivate the imagination", "pushed to new heights", "testament to", "tapestry", "shrouded in mystery", "delve".

SCOPED STORY BIBLE FOR THIS SCENE:
{{story_bible_json}}

SCOPED SCENE FACT PACK (ONLY THIS SCENE'S FACTS, YEARS, AND ENTITIES):
{{fact_pack_json}}

CURRENT SCENE OUTLINE ITEM:
{{current_scene_outline_json}}

EXCLUSIVE FACTS, YEARS & ENTITIES ASSIGNED ONLY TO THIS SCENE:
- `assigned_years`: {{assigned_years}}
- `assigned_entities`: {{assigned_entities}}
- `assigned_facts`:
{{assigned_facts}}

OPENINGS OF ALL PREVIOUS SCENES 1..N-1 (`previous_openings` — DO NOT start with a similar sentence or structure to ANY of these):
{{previous_openings}}

OPENING VARIETY INSTRUCTION FOR THIS SCENE:
{{opening_variety_instruction}}

COMPRESSED 1-SENTENCE SUMMARY OF WHAT HAPPENED SO FAR (max 15 words — zero raw text from previous scene; NEVER copy or restart):
"""
{{last_one_sentence}}
"""

ALREADY_COVERED_DO_NOT_REPEAT (brief dates/facts from earlier scenes 1..N-1):
{{covered_facts}}

FORBIDDEN REPEATED FACTS (DO NOT REPEAT, RESTATE, OR PARAPHRASE ANY OF THESE FACTS/PHRASES):
{{forbidden_repeated_facts}}

OPENING OF NEXT SCENE (do not contradict or repeat it):
"""
{{next_scene_opening}}
"""

REJECTED SCENE TEXT:
"""
{{failed_scene_text}}
"""

{{correction_required}}

EXACT QA REJECTION REASONS (FIX EVERY SINGLE ONE):
{{rejection_reasons}}

Target length: approximately {{target_words}} words (+/- 15%), written in {{language}}.

If ANY QA rejection reason above explicitly points to `chapter_title`, you MUST also return a corrected, clean `"chapter_title"` (diegetic, <= 45 characters, without any unverified person name). Otherwise you may omit `"chapter_title"` or set it to `null`.

Return ONLY valid JSON:
{
  "narration_text": "clean spoken documentary narration for this single scene",
  "chapter_title": null
}
