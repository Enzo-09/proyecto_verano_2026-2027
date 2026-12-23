"""Tests de Episode Fact Sheet, guardarraíl anti-deriva por sección, Evidence Cards y `setting_type`."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from src.models import (
    BlockWriterOutput,
    BlueprintBlock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    ScriptBlueprint,
    ScriptQAReport,
    load_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    detect_repetitive_in_year_openings,
    validate_section_against_fact_sheet,
)
from src.utils import load_channel_config
from src.video_render import select_era_coherent_loops
from src.visual_scenes import (
    build_evidence_card_data,
    infer_environment,
    render_documentary_plate,
    render_evidence_card_html,
    sanitize_archival_date,
)

stage_script = import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


class _SeqFakeLLM(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: type | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {"system": system, "prompt": prompt, "json_schema": json_schema}
        )
        assert self._responses, f"No more fake responses (call #{len(self.calls)})"
        return self._responses.pop(0)


def _resp(content: Any) -> LLMResponse:
    return LLMResponse(content=content, input_tokens=10, output_tokens=20, estimated_cost_usd=0.0, model="fake")


def _lead_masks_card() -> HistoricalCard:
    return HistoricalCard(
        canonical_subject="The Lead Masks Case",
        real_year="1966-08",
        real_location="Morro do Vintém, Niterói, Rio de Janeiro, Brazil",
        setting_type="coastal_hill",
        exact_period="1966-01-01",
        thumbnail_date_label="1966-08",
        specific_location="Morro do Vintém, Niterói, Rio de Janeiro, Brazil",
        key_people=["Manoel Pereira da Cruz", "Miguel José Viana"],
        real_entities=[
            FactSheetEntity(name="Manoel Pereira da Cruz", type="person", verified_role_or_detail="Electronic technician from Campos"),
            FactSheetEntity(name="Miguel José Viana", type="person", verified_role_or_detail="Electronic technician from Campos"),
            FactSheetEntity(name="Morro do Vintém", type="place", verified_role_or_detail="Coastal hill in Niterói"),
        ],
        verified_timeline=[
            FactSheetDate(date="1966-01-01", event="Two technicians plan trip from Campos"),
            FactSheetDate(date="1966-08-17", event="Men depart Campos for Niterói"),
            FactSheetDate(date="1966-08-20", event="Bodies found on Morro do Vintém"),
            FactSheetDate(date="1966-08-25", event="Autopsy fails to identify toxic agent"),
            FactSheetDate(date="1966-09", event="Police review coded notebook instructions"),
        ],
        key_dates=[
            FactSheetDate(date="1966-08-17", event="Men depart Campos for Niterói"),
            FactSheetDate(date="1966-08-20", event="Bodies found on Morro do Vintém"),
        ],
        verifiable_facts=[
            "Both men wore waterproof raincoats over business suits on Morro do Vintém.",
            "Hand-cut lead eye masks were recovered beside Manoel Pereira da Cruz and Miguel José Viana.",
            "A notebook carried a short instruction listing 16:30 arrival and 18:30 capsules.",
        ],
        core_mysteries=[
            "Why did two electronics technicians wear hand-cut lead masks on a hillside in Niterói?",
            "What substance did the coded notebook refer to as capsules?",
        ],
        forbidden_tangents=[
            "Do not invent unrelated shipwrecks such as Mary Celeste or Arctic expeditions",
            "Do not move the story outside Brazil or outside 1966",
        ],
        verified_quotes=["16:30 be at the specified location. 18:30 ingest capsules."],
        legend_or_unconfirmed=["UFO sightings reported nearby remain unconfirmed by official police files."],
        period_material_vocabulary=["lead sheet", "waterproof coat", "pocket notebook", "cruzeiro bills", "plastic bottle"],
        anachronisms_to_avoid=["smartphone", "GPS", "DNA database"],
    )


def test_placeholder_dates_never_survive_fact_sheet_or_archival_formatter() -> None:
    card = _lead_masks_card()
    assert card.exact_period == "1966"
    assert card.real_year == "AUGUST 1966"
    assert card.thumbnail_date_label == "AUGUST 1966"
    assert card.verified_timeline[0].date == "1966"
    assert card.verified_timeline[-1].date == "SEPTEMBER 1966"

    assert sanitize_archival_date("1966-01-01") == "1966"
    assert sanitize_archival_date("1966-08-01") == "AUGUST 1966"
    assert sanitize_archival_date("1966-08") == "AUGUST 1966"
    assert sanitize_archival_date("1966-08-20") == "AUGUST 20, 1966"


def test_validate_section_detects_drift_and_repetitive_in_year_openings() -> None:
    card = _lead_masks_card()
    fs = stage_script._build_fact_sheet_from_card(card)

    drifted_text = (
        "In 1642, a wooden galleon vanished off the coast of Scotland during a 17th-century storm.\n\n"
        "In 1645, sailors in Norway claimed to see the Mary Celeste drifting through thick ice."
    )
    issues = validate_section_against_fact_sheet(
        drifted_text,
        fact_sheet=fs,
        historical_card=card,
        block_index=2,
        is_hook=False,
    )
    kinds = {issue.kind for issue in issues}
    assert "missing_fact_sheet_entity" in kinds
    assert "incoherent_era_or_century" in kinds
    assert "incoherent_location" in kinds
    assert "forbidden_tangent" in kinds
    assert "repetitive_in_year_opening" in kinds

    # Repetitive "In [YEAR]," across consecutive blocks
    rep = detect_repetitive_in_year_openings(
        "In 1966, investigators returned to Morro do Vintém.",
        prev_opened_with_in_year=True,
    )
    assert rep


def test_stage_script_regenerates_drifted_block_immediately_before_next_block(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    card = _lead_masks_card()
    fs = stage_script._build_fact_sheet_from_card(card)

    blueprint = ScriptBlueprint(
        working_topic="The Lead Masks Case",
        era_and_setting="August 1966, Morro do Vintém, Niterói, Brazil",
        environment="coastal_hill",
        core_angle="Two Brazilian electronics technicians found dead wearing lead masks.",
        tone_profile="investigative_documentary",
        fact_sheet=fs,
        visual_anchors=["Morro do Vintém hillside at dusk", "Hand-cut lead masks in police archive"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Masks on the Hillside",
                target_words=100,
                purpose="hook_paradox",
                beats=["Two bodies discovered on Morro do Vintém wearing hand-cut lead masks."],
                exclusive_facts=["Bodies found on August 20, 1966 on Morro do Vintém."],
                do_not_reveal_yet=["Final forensic impasse"],
            ),
            BlueprintBlock(
                block_index=2,
                title="The Notebook Clues",
                target_words=100,
                purpose="turning_point",
                beats=["Police examine the coded notebook found with Manoel Pereira da Cruz."],
                exclusive_facts=["Notebook listed 16:30 arrival and 18:30 capsules."],
                do_not_reveal_yet=[],
            ),
            BlueprintBlock(
                block_index=3,
                title="Unanswered Legacy",
                target_words=100,
                purpose="reflection_outro",
                beats=["Why the Niterói inquiry closed without identifying any poison."],
                exclusive_facts=["Autopsy failed to identify any toxic agent."],
                do_not_reveal_yet=[],
            ),
        ],
    )

    block1_ok = BlockWriterOutput(
        narration_text=(
            "A teenager flying a kite on Morro do Vintém in Niterói found Manoel Pereira da Cruz "
            "and Miguel José Viana lying side by side in waterproof raincoats with hand-cut lead masks."
        ),
        updated_rolling_summary=(
            "A boy discovered Manoel Pereira da Cruz and Miguel José Viana on Morro do Vintém. "
            "Both wore business suits, raincoats, and crude lead eye masks."
        ),
        updated_active_props_and_setting="August 1966, Morro do Vintém, Niterói, Brazil",
        new_facts_or_names_introduced=["Morro do Vintém", "Manoel Pereira da Cruz", "Miguel José Viana"],
    )
    block2_drifted = BlockWriterOutput(
        narration_text=(
            "In 1712, a cargo vessel left Scotland under dark clouds and disappeared in Norway "
            "during an 18th-century winter gale."
        ),
        updated_rolling_summary="HALLUCINATED SCOTTISH SHIPWRECK.",
        updated_active_props_and_setting="1712 Scotland",
        new_facts_or_names_introduced=["Scotland"],
    )
    block2_fixed = BlockWriterOutput(
        narration_text=(
            "Detectives searching the pockets of Manoel Pereira da Cruz recovered a small notebook "
            "with timed instructions for 16:30 and 18:30 alongside cruzeiro banknotes."
        ),
        updated_rolling_summary=(
            "Police recovered a coded notebook from Manoel Pereira da Cruz in Niterói. "
            "The note listed strict times for arriving at the hillside and swallowing capsules."
        ),
        updated_active_props_and_setting="Police evidence room, Niterói, August 1966",
        new_facts_or_names_introduced=["coded notebook", "cruzeiro banknotes"],
    )
    block3_ok = BlockWriterOutput(
        narration_text=(
            "Forensic examiners in Rio de Janeiro could not isolate any toxic compound in Miguel José Viana "
            "or his companion, leaving the Lead Masks Case unresolved in Brazilian records."
        ),
        updated_rolling_summary="The autopsy found no poison, leaving the Lead Masks Case open.",
        updated_active_props_and_setting="Rio de Janeiro archive, 1966",
        new_facts_or_names_introduced=["toxicology failure"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    # Sequence: card -> blueprint -> block1 -> block2 (drifted) -> block2 (immediate regen!) -> block3 -> QA -> preflight
    llm = _SeqFakeLLM(
        [
            _resp(card),
            _resp(blueprint),
            _resp(block1_ok),
            _resp(block2_drifted),
            _resp(block2_fixed),
            _resp(block3_ok),
            _resp(qa_pass),
            _resp("not-json-trigger-fallback"),
        ]
    )

    result = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261223_drift_guard",
        test_mode=False,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=llm,
    )

    # 02a_fact_sheet.json persisted with Episode Fact Sheet fields
    fs_saved = load_json_model(FactSheet, runs_dir / "20261223_drift_guard" / "02a_fact_sheet.json")
    assert fs_saved.canonical_subject == "The Lead Masks Case"
    assert fs_saved.setting_type == "coastal_hill"
    assert fs_saved.real_year == "AUGUST 1966"
    assert len(fs_saved.verified_timeline) == 5

    # Block 3's prompt MUST contain the FIXED Block 2 summary and NEVER the hallucinated Scottish shipwreck
    block3_call = llm.calls[5]
    assert "HALLUCINATED SCOTTISH SHIPWRECK" not in block3_call["system"]
    assert "coded notebook" in block3_call["system"]
    assert "The Lead Masks Case" in block3_call["system"]
    assert "LEGADO" in block3_call["system"]

    full_text = " ".join(sc.narration_text for sc in result.script.scenes)
    assert "Scotland" not in full_text
    assert "Morro do Vintém" in full_text


def test_evidence_card_sync_html_layout_and_proportional_pillow_render(tmp_path: Path) -> None:
    card = _lead_masks_card()
    fs = stage_script._build_fact_sheet_from_card(card)
    scene_text = (
        "On August 20, 1966, investigators photographed hand-cut lead eye masks beside "
        "Manoel Pereira da Cruz on Morro do Vintém."
    )

    ev_data = build_evidence_card_data(
        file_number=1,
        scene_text=scene_text,
        chapter_title="The Hillside Discovery",
        fact_sheet=fs,
        historical_card=card,
        theme="coastal_hill",
        segment_index=0,
    )
    assert "01-01" not in ev_data.date
    assert ev_data.date == "AUGUST 20, 1966"
    assert "Morro do Vintém" in ev_data.location
    assert "Manoel Pereira da Cruz" in ev_data.subjects
    assert ev_data.status in {"UNRESOLVED", "OPEN DOSSIER"}
    assert len(ev_data.key_evidence) >= 2
    assert ev_data.excerpt_text

    # HTML/CSS layout verification
    rendered_html = render_evidence_card_html(ev_data)
    assert "EVIDENCE FILE #01" in rendered_html
    assert "KEY EVIDENCE" in rendered_html
    assert "STATUS" in rendered_html
    assert "AUGUST 20, 1966" in rendered_html
    assert "1966-01-01" not in rendered_html
    assert "justify-content: space-between" in rendered_html
    assert "meta-grid" in rendered_html

    # Pillow render proportional occupancy check (lower half of card y=45%..78% must NOT be empty flat background)
    out_png = tmp_path / "evidence_card.png"
    render_documentary_plate(
        out_png,
        shot_type="evidence_dossier",
        theme="coastal_hill",
        segment_index=0,
        width=1280,
        height=720,
        historical_card=card,
        fact_sheet=fs,
        scene_text=scene_text,
        chapter_title="The Hillside Discovery",
        evidence_card_number=1,
    )
    assert out_png.is_file()
    with Image.open(out_png) as img:
        lower_card_crop = img.crop((int(1280 * 0.14), int(720 * 0.48), int(1280 * 0.86), int(720 * 0.78)))
        stat = ImageStat.Stat(lower_card_crop.convert("L"))
        # Non-trivial variance and bright text pixels prove panels/text fill the lower portion (no 60% empty void)
        assert stat.stddev[0] > 8.0
        assert stat.extrema[0][1] > 180


def test_setting_type_blocks_maritime_loops_on_terrestrial_cases(tmp_path: Path) -> None:
    loops_dir = tmp_path / "loops"
    loops_dir.mkdir()
    ocean_clip = loops_dir / "11028763-hd_1920_1080_60fps.mp4"
    neutral_clip = loops_dir / "synthetic_dark_loop.mp4"
    ocean_clip.write_bytes(b"fake-ocean")
    neutral_clip.write_bytes(b"fake-neutral")
    (loops_dir / "catalog.yaml").write_text(
        (REPO_ROOT / "assets" / "loops" / "catalog.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    for terrestrial_setting in ("coastal_hill", "urban_archive", "forest"):
        fs = FactSheet(
            canonical_subject="Terrestrial Case",
            real_year="1966",
            real_location="Niterói, Brazil",
            setting_type=terrestrial_setting,
        )
        assert infer_environment(fact_sheet=fs) == terrestrial_setting
        selected = select_era_coherent_loops(
            loops_dir=loops_dir,
            fact_sheet=fs,
            channel_mode="archive_documentary",
            fallback_loop_asset="11028763-hd_1920_1080_60fps.mp4",
        )
        assert all(p.name != "11028763-hd_1920_1080_60fps.mp4" for p in selected)

    # Maritime setting_type DOES allow maritime/ocean loop
    maritime_fs = FactSheet(
        canonical_subject="Maritime Case",
        real_year="1947",
        real_location="Strait of Malacca",
        setting_type="maritime",
    )
    selected_maritime = select_era_coherent_loops(
        loops_dir=loops_dir,
        fact_sheet=maritime_fs,
        channel_mode="archive_documentary",
    )
    assert any(p.name == "11028763-hd_1920_1080_60fps.mp4" for p in selected_maritime)
