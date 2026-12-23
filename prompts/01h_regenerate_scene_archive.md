You are rewriting ONLY Scene {{scene_id}} of {{total_scenes}} for an objective historical documentary ("{{channel_name}}", language: {{language}}) because this single scene failed deterministic Story Bible QA.

MANDATORY ENGLISH CONTINUITY & ANTI-DRIFT RULE (NON-NEGOTIABLE):
- This scene MUST continue the exact same case (`canonical_subject`) strictly within `canonical_location` and `canonical_timeframe` from the `LOCKED STORY BIBLE`.
- It is STRICTLY FORBIDDEN to change countries or cities outside `canonical_location`, jump to different or unrelated cases, invent subplots or characters outside `canonical_entities`, or invent/alter any day, month, or year from `verified_timeline`.
- Mention at least one entity from `canonical_subject` or `canonical_entities` explicitly so this scene is unambiguously anchored to the case.
- Use EXCLUSIVELY the exact dates in `verified_timeline` whenever mentioning those milestones; never invent alternative months or years for the same event.
- Avoid unnecessary French, Latin, or German words or phrases that an English TTS voice will mispronounce; use their natural English equivalents instead (except required proper nouns in `canonical_entities`).
- Write strictly in objective 3rd-person documentary prose (NO 2nd-person pronouns like "you"/"your", NO Markdown headings, NO chapter/scene numbering, NO bracketed stage directions, NO abbreviated titles with periods like "Dr."/"Mr."/"St.").

LOCKED STORY BIBLE (SINGLE SOURCE OF TRUTH):
{{story_bible_json}}

CURRENT SCENE OUTLINE ITEM:
{{current_scene_outline_json}}

LAST 2 SENTENCES OF PREVIOUS SCENE (continue smoothly from here without repeating them):
"""
{{last_two_sentences}}
"""

OPENING OF NEXT SCENE (do not contradict or repeat it):
"""
{{next_scene_opening}}
"""

REJECTED SCENE TEXT:
"""
{{failed_scene_text}}
"""

EXACT QA REJECTION REASONS (FIX EVERY SINGLE ONE):
{{rejection_reasons}}

Target length: approximately {{target_words}} words (+/- 15%), written in {{language}}.

Return ONLY valid JSON:
{
  "narration_text": "clean spoken documentary narration for this single scene"
}
