You are performing a micro-rewrite of ONLY the opening sentence of Scene 1 for an objective historical documentary ("{{channel_name}}", language: {{language}}).

PROBLEM TO FIX:
- The current first sentence opens with a dry date/year prefix or encyclopedic formula (`{{weak_opening_reason}}`).

RULES (NON-NEGOTIABLE):
- Rewrite ONLY the first sentence (or split it into two short sentences if moving the year to the second sentence) in {{language}}.
- Remove the leading "In <year/century>," prefix from the opening sentence — start directly with a concrete physical detail, paradox, or mystery hook, and move the year/date naturally into the second sentence (or later in the first sentence).
- Preserve EVERY historical fact, name, and year from the original opening. DO NOT invent people, quotes, or new dates.
- Keep strictly objective 3rd-person documentary prose (NO "you"/"your", NO meta-text, NO abbreviated titles like "Dr."/"Mr."/"St.").
- Ensure the rewritten opening transitions smoothly into `REST OF SCENE 1`.

CURRENT FIRST SENTENCE (MUST BE REWRITTEN):
"""
{{current_first_sentence}}
"""

REST OF SCENE 1 (keep consistent; your rewritten opening will be placed directly before this):
"""
{{rest_of_scene}}
"""

Return ONLY valid JSON:
{
  "narration_text": "Your rewritten opening sentence (or two short sentences if moving the year to sentence 2) that leads naturally into the rest of Scene 1.",
  "chapter_title": null
}
