You are rewriting ONLY Scene {{scene_id}} of {{total_scenes}} for an objective historical documentary ("{{channel_name}}", language: {{language}}) because this single scene failed deterministic Story Bible QA.

MANDATORY ENGLISH CONTINUITY & ANTI-DRIFT RULE (NON-NEGOTIABLE):
- This scene MUST continue the exact same case (`canonical_subject`) strictly within `canonical_location` and `canonical_timeframe` from the `LOCKED STORY BIBLE`.
- It is STRICTLY FORBIDDEN to change countries or cities outside `canonical_location`, jump to different or unrelated cases, invent subplots or characters outside `canonical_entities`, or invent/alter any day, month, or year from `verified_timeline`.
- Mention at least one entity from `canonical_subject` or `canonical_entities` explicitly so this scene is unambiguously anchored to the case.
- Use EXCLUSIVELY the exact dates in `verified_timeline` whenever mentioning those milestones; never invent alternative months or years for the same event.
- Avoid unnecessary French, Latin, or German words or phrases that an English TTS voice will mispronounce; use their natural English equivalents instead (except required proper nouns in `canonical_entities`).
- STRICT NO-META-TEXT RULE: `narration_text` MUST contain ONLY spoken documentary narration. NEVER include meta-commentary or scene summaries such as "This scene...", "In this chapter...", "Setting the stage...", "In this section...", or "introduces the...".
- STRICT HISTORICAL PRECISION RULE: If you are not 100% certain of an exact year or ruler/monarch name, use verifiable general references (e.g., "early 12th century", "a successor ruler") instead of inventing dates or names.
- STRICT ANTI-REPETITION RULE: Continue directly from `LAST 2-3 SENTENCES OF PREVIOUS SCENE` and DO NOT restart the topic from scratch or repeat any fact listed in `ALREADY COVERED FACTS`.
- Write strictly in objective 3rd-person documentary prose (NO 2nd-person pronouns like "you"/"your", NO Markdown headings, NO chapter/scene numbering, NO bracketed stage directions, NO abbreviated titles with periods like "Dr."/"Mr."/"St.").
- STRICT GROUNDING RULE: NEVER invent names of historians, curators, archaeologists, or characters absent from `FACT PACK` `verified_entities`. NEVER invent direct quotes not present in `FACT PACK`. NEVER write fictionalized/novelized character emotions or dramatic pulp descriptions. NEVER start with the same opening sentence as any earlier scene.

LOCKED STORY BIBLE (SINGLE SOURCE OF TRUTH):
{{story_bible_json}}

VERIFIED EXTERNAL FACT PACK (CLOSED GROUNDING SOURCE):
{{fact_pack_json}}

CURRENT SCENE OUTLINE ITEM:
{{current_scene_outline_json}}

EXCLUSIVE FACTS ASSIGNED ONLY TO THIS SCENE (`assigned_facts` — develop ONLY these new facts):
{{assigned_facts}}

ALLOWED YEARS FOR THIS EPISODE (`allowed_years` — DO NOT introduce any year outside this verified list):
{{allowed_years}}

OPENINGS OF ALL PREVIOUS SCENES 1..N-1 (`previous_openings` — DO NOT start with a similar sentence or structure to ANY of these):
{{previous_openings}}

LAST 2-3 SENTENCES OF PREVIOUS SCENE (continue smoothly from here without restarting or repeating them):
"""
{{last_three_sentences}}
"""

ALREADY COVERED FACTS (DO NOT REPEAT OR RE-INTRODUCE):
{{covered_facts}}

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
