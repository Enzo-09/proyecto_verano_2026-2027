You are performing a SURGICAL TEMPORAL EDIT on Scene {{scene_id}} of {{total_scenes}} for "{{channel_name}}" (language: {{language}}).

ALLOWED TIME WINDOW FOR THIS SCENE: [{{time_window}}]
FORBIDDEN YEAR(S) TO REMOVE: [{{offending_years}}]

EXACT SENTENCE(S) CONTAINING THE FORBIDDEN YEAR(S):
{{offending_sentences}}

CURRENT SCENE DRAFT:
"""
{{current_draft}}
"""

INSTRUCTION:
Rewrite or remove ONLY the sentences that mention [{{offending_years}}] to keep the paragraph strictly within [{{time_window}}], keeping the rest of the text intact and ending every sentence completely.

RULES:
- NEVER mention ANY of these forbidden years: [{{offending_years}}].
- Do NOT introduce any new dates outside [{{time_window}}].
- Keep the rest of the draft's prose, factual meaning, and third-person documentary tone intact.
- End every sentence cleanly with a period (no truncated endings, no Markdown, no meta-commentary).
- Write strictly in {{language}}.
- Output ONLY valid JSON:
{
  "narration_text": "The surgically edited scene narration text.",
  "chapter_title": null
}
