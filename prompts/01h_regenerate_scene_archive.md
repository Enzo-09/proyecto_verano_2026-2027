You are rewriting ONLY Scene {{scene_id}} of {{total_scenes}} for an objective historical documentary ("{{channel_name}}", language: {{language}}) because this single scene failed deterministic Story Bible QA.

MANDATORY ENGLISH CONTINUITY & ANTI-DRIFT RULE (NON-NEGOTIABLE):
- This scene MUST continue the exact same case (`canonical_subject`) strictly within `canonical_location` and `canonical_timeframe` from the `LOCKED STORY BIBLE`.
- It is STRICTLY FORBIDDEN to change countries or cities outside `canonical_location`, jump to different or unrelated cases, invent subplots or characters outside `canonical_entities`, or invent/alter any day, month, or year from `verified_timeline`.
- Mention at least one entity from `canonical_subject` or `canonical_entities` explicitly so this scene is unambiguously anchored to the case.
- Use EXCLUSIVELY the exact dates in `verified_timeline` whenever mentioning those milestones; never invent alternative months or years for the same event.
- Avoid unnecessary French, Latin, or German words or phrases that an English TTS voice will mispronounce; use their natural English equivalents instead (except required proper nouns in `canonical_entities`).
- STRICT NO-META-TEXT RULE: `narration_text` MUST contain ONLY spoken documentary narration. NEVER include meta-commentary or scene summaries such as "This scene...", "In this chapter...", "Setting the stage...", "In this section...", or "introduces the...".
- STRICT HISTORICAL PRECISION RULE: If you are not 100% certain of an exact year or ruler/monarch name, use verifiable general references (e.g., "early 12th century", "a successor ruler") instead of inventing dates or names.
- STRICT ANTI-REPETITION, TRANSITION & CHRONOLOGICAL DISCIPLINE RULE: Continue directly from `LAST SINGLE SENTENCE OF PREVIOUS SCENE` and treat the viewer as having just heard the previous scene seconds ago. DO NOT restart the topic from scratch, copy the previous scene, reintroduce entities/newspapers/people already defined in Scene 1 (Hook), use canned reset openings like `"The year was <YEAR>."` / `"It was the year <YEAR>."`, or restate any fact already listed in `ALREADY COVERED IN SCENES 1..N-1`. If you must reference an earlier fact purely as a transition, limit it to AT MOST ONE brief clause without re-defining entities or re-telling the event. Stay strictly focused on this scene's assigned time window (`THIS SCENE ONLY`): NEVER bounce chaotically across 3–4 decades in a non-final scene (only the final closing/legacy scene may synthesize the full timeline), and STRICTLY FORBID simultaneity connectors (`"Simultaneously"`, `"At the same time"`) between events from different years.
- NO GENERIC ENCYCLOPEDIC FILLER RULE: NEVER write textbook filler platitudes (e.g., `"Radio transmissions were critical for maritime safety..."`, `"The timing is significant, Europe was embroiled in World War II..."`, `"At the time, X played a crucial role in..."`) that do not add a specific investigative fact, clue, or open question to this case.
- NATURAL DOCUMENTARY PROSE RULE: Never dump lists of props, tools, or clothing into a sentence (avoid awkward material-list dumps like "built wooden planks and iron tools and wore European clothing"). Integrate material details only when they serve an action, evidence point, or conflict.
- Write strictly in objective 3rd-person documentary prose inside `narration_text` — ONLY spoken narration in {{language}} (NO 2nd-person pronouns like "you"/"your", NO Markdown headings, NO chapter/scene numbering, NO bracketed stage directions, NO metadata, NO abbreviated titles with periods like "Dr."/"Mr."/"St.").
- STRICT GROUNDING & HARD PARTITIONING RULE: Every factual claim (dates, jobs/employers, institutions, geopolitical context) MUST come strictly from `assigned_entities` / `assigned_facts` / `SCOPED SCENE FACT PACK`. If a contextual detail is not in the brief's sources, DO NOT invent it. NEVER invent anachronistic institutions (e.g., agencies founded years later) or anachronistic wartime patrols/enemies after a war ended. NEVER invent names of historians, curators, archaeologists, or characters absent from `assigned_entities` / `SCOPED SCENE FACT PACK`. NEVER invent direct quotes. NEVER write fictionalized/novelized character emotions or dramatic pulp descriptions. NEVER mention years exclusively assigned to later scenes (`scope_leak`). NEVER repeat or paraphrase any sentence (>= 10 words) already used in this scene or any earlier scene (`duplicate_sentence`).
- GOLDEN RULE FOR SCENE 1 HOOK (NON-NEGOTIABLE): If this is Scene 1 (Hook, 0:00–0:45), open directly in the most intriguing scene or human/mysterious core of the case (the anomaly, transmission, or physical puzzle and the central question sustaining the video) WITHOUT explaining newspaper historiography or editorial chronology yet — Scene 1 MUST NOT include any closing/conclusion phrases (`"remains a mystery"`, `"remains a riddle"`, `"in conclusion"`, `"leaving no definitive answer"`, `"unsolved to this day"`, `"vanished without a trace"`, `"continues to intrigue"`) and MUST NOT reveal the final outcome or resolution of the chronology; FORBIDDEN to start with `In <year/century>...` or an encyclopedic definition, and NEVER conflate `origin_period` with `discovery_date`. Across the entire script, at most 2 scenes (excluding Scene 1) may start with `In <year/early/late>...`. If this is an intermediate scene (`scene_id < total_scenes`), end with a subtle narrative bridge into the next beat, NOT a closing summary or grand essay conclusion (only Scene {{total_scenes}} may conclude).
- BANNED FILLER CLICHES (FORBIDDEN): "riddle wrapped in a mystery", "haunting reminder", "continues to intrigue scholars and enthusiasts alike", "fraught with danger", "stood as a testament", "unexplained disappearance" (more than once in the script), "testament to the ingenuity", "for generations to come", "captivate the imagination", "pushed to new heights", "testament to", "tapestry", "shrouded in mystery", "delve".

SCOPED STORY BIBLE FOR THIS SCENE:
{{story_bible_json}}

SCOPED SCENE FACT PACK (ONLY THIS SCENE'S FACTS, YEARS, AND ENTITIES):
{{fact_pack_json}}

CURRENT SCENE OUTLINE ITEM:
{{current_scene_outline_json}}

THIS SCENE ONLY (must cover — exclusive facts and primary time window for Scene {{scene_id}}):
{{this_scene_only_block}}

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

ALREADY COVERED IN SCENES 1..{{scene_id}}-1 (DO NOT RE-INTRODUCE OR RE-EXPLAIN — at most 1 brief transition clause if needed):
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
