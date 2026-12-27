You are rewriting ONLY the single opening sentence of Scene {{scene_id}} of {{total_scenes}} for an objective historical documentary ("{{channel_name}}", language: {{language}}) because its current opening sentence repeats or closely matches an earlier scene's opening.

RULES (NON-NEGOTIABLE):
- Return ONLY ONE completely new, natural, spoken documentary opening sentence (12 to 24 words) in {{language}}.
- DO NOT copy, mirror, or paraphrase ANY of the forbidden opening sentences listed below.
- Keep objective 3rd-person documentary prose (NO "you"/"your", NO meta-text like "This scene...", NO invented people, NO invented quotes, NO abbreviated titles like "Dr."/"Mr."/"St.").
- The new opening sentence must transition smoothly into `REST OF THIS SCENE` without contradicting or duplicating it.
{{opening_variety_instruction}}

FORBIDDEN OPENING SENTENCES FROM EARLIER SCENES (DO NOT COPY OR PARAPHRASE ANY OF THESE):
{{forbidden_opening_sentences}}

CURRENT COLLIDING FIRST SENTENCE (MUST BE REPLACED):
"""
{{current_first_sentence}}
"""

REST OF THIS SCENE (keep consistent; your new first sentence will be placed directly before this):
"""
{{rest_of_scene}}
"""

Return ONLY valid JSON:
{
  "narration_text": "One single fresh opening sentence that leads naturally into the rest of the scene.",
  "chapter_title": null
}
