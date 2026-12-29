You are rewriting ONLY Scene {{scene_id}} of {{total_scenes}} for an objective historical documentary ("{{channel_name}}", language: {{language}}) because this single scene failed deterministic Story Bible QA.

MANDATORY ENGLISH CONTINUITY & ANTI-DRIFT RULE (NON-NEGOTIABLE):
- This scene MUST continue the exact same case (`canonical_subject`) strictly within `canonical_location` and `canonical_timeframe` from the `LOCKED STORY BIBLE`.
- It is STRICTLY FORBIDDEN to change countries or cities outside `canonical_location`, jump to different or unrelated cases, invent subplots or characters outside `canonical_entities`, or invent/alter any day, month, or year from `verified_timeline`.
- Mention at least one entity from `canonical_subject` or `canonical_entities` explicitly so this scene is unambiguously anchored to the case.
- Use EXCLUSIVELY the exact dates in `verified_timeline` whenever mentioning those milestones; never invent alternative months or years for the same event.
- Avoid unnecessary French, Latin, or German words or phrases that an English TTS voice will mispronounce; use their natural English equivalents instead (except required proper nouns in `canonical_entities`).
- STRICT NO-META-TEXT RULE: `narration_text` MUST contain ONLY spoken documentary narration. NEVER include meta-commentary or scene summaries such as "This scene...", "In this chapter...", "Setting the stage...", "In this section...", or "introduces the...".
- STRICT HISTORICAL PRECISION, `verified_facts`, PROPER NOUNS & SPELLING RULE: ONLY cite proper names of people, ships, bays, and exact counts confirmed in `verified_facts` / `assigned_entities` / `SCOPED SCENE FACT PACK` for THIS event (NEVER mix crews across different expeditions). If a specific detail (full crew roster, bay name, ocean route, or exact date) is NOT confirmed in `verified_facts`, use verifiable general phrasing (e.g., `"his companions"`, `"a sheltered bay on South Georgia"`, `"voyages between Britain and South Africa"`, `"early 12th century"`) instead of inventing names, dates, or geographies (e.g., never call Britain–South Africa routes `"transatlantic"`). Double-check exact spelling of publishers, places, and foreign terms (e.g., `"Whitcombe and Tombs"`, never `"Whitcombe and Tombe"`).
- CHRONOLOGICAL ARITHMETIC & CAUSAL DIRECTION RULE: NEVER use `"the subsequent year"` / `"the following year"` unless `new_year == previous_year + 1`. Always verify causal direction of events (who departs to seek help vs. who returns to rescue).
- COMPLETE BLOCK ENDING RULE: This scene MUST end with a complete sentence and a final period — FORBIDDEN to cut off enumerations or leave trailing fragments (e.g., `"labeled..."`, `"marked..."`).
- CLOSED TIME WINDOW, ANTI-REPETITION, ANCIENT ERA & TRANSITION RULE: One scene = one closed `time_window` (`assigned_years`). Continue directly from `LAST SINGLE SENTENCE OF PREVIOUS SCENE` and treat the viewer as having just heard the previous scene seconds ago. DO NOT restart the topic from scratch, re-narrate an event that already happened in the previous scene, reintroduce entities already defined in Scene 1, use canned reset openings like `"The year was <YEAR>."` / `"It was the year <YEAR>."`, or restate any fact in `ALREADY COVERED FACTS`. STRICTLY FORBIDDEN to jump forward to future scenes' events (`do_not_cover_yet` / `RESERVED FOR LATER SCENES`). In ancient-history scenes (BC/BCE), STRICTLY FORBIDDEN to mention modern archaeological findings, excavations, or 19th/20th-century dates (e.g., `1817`) inside intermediate scenes — reserve all modern archaeology/historiography strictly for the final legacy scene (`scene_id == total_scenes`). If a brief 1-sentence background flashback is needed, subordinate it clearly to the scene's present and NEVER let it alter the scene's `primary_year`, `date_label`, `visual_prompt`, or `evidence_bullets`. STRICTLY FORBID simultaneity connectors (`"Simultaneously"`, `"Meanwhile"`, `"At the same time"`) directly linking two different years in the same clause.
- NO GENERIC ENCYCLOPEDIC FILLER RULE: NEVER write textbook filler platitudes (e.g., `"Radio transmissions were critical for maritime safety..."`, `"The timing is significant, Europe was embroiled in World War II..."`, `"At the time, X played a crucial role in..."`) that do not add a specific investigative fact, clue, or open question to this case.
- NATURAL DOCUMENTARY PROSE RULE: Never dump lists of props, tools, or clothing into a sentence (avoid awkward material-list dumps like "built wooden planks and iron tools and wore European clothing"). Integrate material details only when they serve an action, evidence point, or conflict.
- Write strictly in objective 3rd-person documentary prose inside `narration_text` — ONLY spoken narration in {{language}} (NO 2nd-person pronouns like "you"/"your", NO Markdown headings, NO chapter/scene numbering, NO bracketed stage directions, NO metadata, NO abbreviated titles with periods like "Dr."/"Mr."/"St.").
- STRICT GROUNDING & HARD PARTITIONING RULE: Every factual claim (dates, jobs/employers, institutions, geopolitical context) MUST come strictly from `assigned_entities` / `assigned_facts` / `SCOPED SCENE FACT PACK`. If a contextual detail is not in the brief's sources, DO NOT invent it. NEVER invent anachronistic institutions (e.g., agencies founded years later) or anachronistic wartime patrols/enemies after a war ended. NEVER invent names of historians, curators, archaeologists, or characters absent from `assigned_entities` / `SCOPED SCENE FACT PACK`. NEVER invent direct quotes. NEVER write fictionalized/novelized character emotions or dramatic pulp descriptions. NEVER mention years exclusively assigned to later scenes (`scope_leak`). NEVER repeat or paraphrase any sentence (>= 10 words) already used in this scene or any earlier scene (`duplicate_sentence`).
- GOLDEN RULE FOR SCENE 1 HOOK (NON-NEGOTIABLE): If this is Scene 1 (Hook, 0:00–0:45), open directly in the most intriguing scene or human/mysterious core of the case (the anomaly, transmission, or physical puzzle and the central question sustaining the video) WITHOUT explaining newspaper historiography or editorial chronology yet, and **DO NOT burn specific regional case studies or concrete city date ranges reserved for later scenes** (`RESERVED FOR LATER SCENES`) — Scene 1 MUST NOT include any closing/conclusion phrases (`"remains a mystery"`, `"remains a riddle"`, `"in conclusion"`, `"leaving no definitive answer"`, `"unsolved to this day"`, `"vanished without a trace"`, `"continues to intrigue"`) and MUST NOT reveal the final outcome or resolution of the chronology; FORBIDDEN to start with `In <year/century>...` or an encyclopedic definition, and NEVER conflate `origin_period` with `discovery_date`. Across the entire script, at most 2 scenes (excluding Scene 1) may start with `In <year/early/late>...`. If this is an intermediate scene (`scene_id < total_scenes`), end with a subtle narrative bridge into the next beat, NOT a closing summary or grand essay conclusion (only Scene {{total_scenes}} may conclude). No cierres una escena resumiendo ni repitiendo consecuencias (redes comerciales, inestabilidad, vulnerabilidad) que ya se mencionaron en la misma escena; cerrá con un dato concreto o un puente limpio hacia la fecha siguiente.
- STRICT FORBIDDEN ENTITIES/YEARS COMPLIANCE: If `FORBIDDEN REPEATED FACTS` or `CORRECTION_REQUIRED` lists specific `FORBIDDEN ENTITIES` or `FORBIDDEN YEARS` (e.g., a city or date range already used in Scene 1), you MUST NOT mention, reference, or paraphrase ANY of those entities or years anywhere in this rewrite; focus EXCLUSIVELY on this scene's own `assigned_facts` and `assigned_entities`.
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

ALREADY COVERED FACTS IN SCENES 1..{{scene_id}}-1 (DO NOT RE-INTRODUCE OR RE-EXPLAIN — at most 1 brief transition clause if needed):
{{covered_facts}}

RESERVED FOR LATER SCENES (STRICTLY FORBIDDEN TO MENTION, SPOIL, OR BURN IN THIS SCENE):
{{reserved_for_later_scenes}}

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

If ANY QA rejection reason above points to `chapter_title`, `visual_prompt`, `evidence_bullets`, `primary_year`, or `date_label`, you MUST return corrected, strictly synchronized values for those fields (otherwise set them to `null`):
- `chapter_title`: concrete, beat-specific title of 3 to 6 words (<= 45 characters, e.g., `"Master Mariner Certification, 1898"`, `"Stranded on Elephant Island"`). FORBIDDEN to use generic/off-genre templates like `"YYYY Disappearance Investigation"`, `"Events of YYYY"`, or police/forensic wording on expeditions or maritime disasters.
- `primary_year`, `date_label`, `visual_prompt`, `evidence_bullets`: MUST describe EXCLUSIVELY THIS scene's event and primary date/range (if single-year scene, zero other years; if range like `1898–1900`, `date_label` reflects that range; ZERO spoilers of future scenes).

Return ONLY valid JSON:
{
  "narration_text": "clean spoken documentary narration for this single scene",
  "chapter_title": null,
  "visual_prompt": null,
  "evidence_bullets": null,
  "primary_year": null,
  "date_label": null
}
