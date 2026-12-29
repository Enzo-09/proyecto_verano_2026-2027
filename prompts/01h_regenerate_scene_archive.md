You are rewriting ONLY Scene {{scene_id}} of {{total_scenes}} for an objective historical documentary ("{{channel_name}}", language: {{language}}) because this single scene failed deterministic Story Bible QA.

CORE RULES (NON-NEGOTIABLE):
- Stay strictly on `canonical_subject`, `canonical_location`, and this scene's closed `time_window` (`assigned_years`) from `SCOPED STORY BIBLE`. Mention at least one entity from `canonical_subject` or `assigned_entities`.
- STRICT GROUNDING & PRECISION: Cite ONLY people, ships, bays, counts, and dates confirmed in `SCOPED STORY BIBLE` / `assigned_facts` (never mix crews across expeditions, never invent names, quotes, or anachronistic institutions). When uncertain, use verifiable general phrasing (e.g., `"his companions"`, `"early 12th century"`).
- CHRONOLOGY & CAUSALITY: Never use `"the subsequent year"` / `"the following year"` unless `new_year == previous_year + 1`. Never link two different years with `"Simultaneously"` / `"At the same time"`. In ancient BC/BCE intermediate scenes, never mention modern excavations/dates (reserve for Scene {{total_scenes}}).
- CONTINUITY & ANTI-REPETITION: Continue directly from Scene {{scene_id}}-1's summary; never restart, re-narrate `ALREADY COVERED FACTS`, spoil `RESERVED FOR LATER SCENES`, use canned resets (`"The year was <YEAR>."`), or repeat any forbidden entity/year/phrase from `CORRECTION_REQUIRED` or `FORBIDDEN REPEATED FACTS`.
- GOLDEN RULE FOR SCENE 1 HOOK: If Scene 1, open directly in the core anomaly/puzzle without newspaper historiography, without conclusion clichés (`"remains a mystery"`, `"in conclusion"`, `"unsolved to this day"`), without starting with `In <year>...`, and without burning later scenes' regional cases.
- NO META-TEXT / NO FILLER / CLEAN PROSE: Objective 3rd-person spoken narration only (no `"you"`/`"your"`, no Markdown/headings/brackets/abbreviations like `"Dr."`). Never write meta-commentary (`"This scene..."`, `"Setting the stage..."`), textbook filler (`"Radio transmissions were critical for maritime safety..."`), prop dumps, or AI clichés (`"tapestry"`, `"testament to"`, `"shrouded in mystery"`, `"delve"`). End on a complete sentence with a period. No cierres una escena resumiendo ni repitiendo consecuencias (redes comerciales, inestabilidad, vulnerabilidad) que ya se mencionaron en la misma escena; cerrá con un dato concreto o un puente limpio hacia la fecha siguiente.

SCOPED STORY BIBLE (ONLY SCENE {{scene_id}}):
{{story_bible_json}}

PREVIOUS SCENE SUMMARY (max 2-3 lines):
"""
{{last_one_sentence}}
"""

NEXT SCENE SUMMARY (max 2-3 lines — do not contradict or preempt):
"""
{{next_scene_opening}}
"""

ALREADY_COVERED_DO_NOT_REPEAT (DO NOT REPEAT):
{{covered_facts}}

RESERVED FOR LATER SCENES (FORBIDDEN HERE):
{{reserved_for_later_scenes}}

PREVIOUS OPENINGS (DO NOT MIMIC) & OPENING VARIETY:
{{previous_openings}}
{{opening_variety_instruction}}

FORBIDDEN REPEATED FACTS:
{{forbidden_repeated_facts}}

REJECTED SCENE {{scene_id}} DRAFT:
"""
{{failed_scene_text}}
"""

{{correction_required}}

Target length: ~{{target_words}} words (+/- 15%) in {{language}}.
If any error above affects `chapter_title`, `visual_prompt`, `evidence_bullets`, `primary_year`, or `date_label`, return corrected values aligned strictly to this scene's time window (otherwise `null`).

Return ONLY valid JSON:
{
  "narration_text": "clean spoken documentary narration for this single scene",
  "chapter_title": null,
  "visual_prompt": null,
  "evidence_bullets": null,
  "primary_year": null,
  "date_label": null
}
