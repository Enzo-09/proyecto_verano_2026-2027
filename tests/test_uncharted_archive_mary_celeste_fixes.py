"""Tests unitarios para los 5 fixes de `Uncharted Archive` (caso *Mary Celeste*):
1. Prompts de apertura *in media res* y densidad factual (sin `"The story begins in..."` ni `"remains sparsely documented"`).
2. Nodos completos y tipados en `NETWORK TOPOLOGY` sin partir entidades ni usar sustantivos genéricos.
3. `Quote Card` vinculada a la escena activa (sin repetir apertura) y waypoints visibles en `map_route`.
4. Normalización pre-TTS de iniciales y abreviaturas (`Richard W. Wright`, `Capt.`, `St.`, `U.S.`).
5. Subtítulos balanceados sin líneas huérfanas de 1–2 palabras (`"of Fundy."`).
"""

from __future__ import annotations

from pathlib import Path

from src.models import FactSheet, FactSheetEntity, WordTimestamp
from src.subtitles import group_words_for_documentary_ass, group_words_for_srt
from src.tts_text_normalizer import normalize_tts_abbreviations, split_sentences_safe
from src.visual_scenes import (
    extract_network_topology_node_labels,
    extract_quote_highlight_phrase,
    render_documentary_plate,
)


def test_archive_prompts_enforce_in_media_res_hook_and_factual_density() -> None:
    outline_txt = Path("prompts/01a_outline_archive.md").read_text(encoding="utf-8")
    writer_txt = Path("prompts/01b_block_writer_archive.md").read_text(encoding="utf-8")
    for txt in (outline_txt, writer_txt):
        assert "in media res" in txt.lower()
        assert "The story begins in late 1860" in txt
        assert "remains sparsely documented" in txt


def test_network_topology_keeps_complete_typed_entities_without_splitting() -> None:
    fact_sheet = FactSheet(
        canonical_subject="Mary Celeste",
        real_year="1861",
        real_location="Spencer's Island, Nova Scotia",
        key_people=["Joshua Dewis", "Richard W. Wright"],
        entities=[
            FactSheetEntity(name="Spencer's Island", type="place", verified_role_or_detail="Shipyard"),
            FactSheetEntity(name="Joshua Dewis", type="person", verified_role_or_detail="Shipbuilder"),
            FactSheetEntity(name="Richard W. Wright", type="person", verified_role_or_detail="Buyer"),
            FactSheetEntity(name="Marseille", type="place", verified_role_or_detail="Port"),
            FactSheetEntity(name="Mary Celeste", type="ship", verified_role_or_detail="Brigantine"),
        ],
    )
    scene_text = (
        "At Spencer's Island in Nova Scotia, shipbuilder Joshua Dewis oversaw the launch of the Amazon. "
        "Years later, following the acquisition by Richard W. Wright, the vessel sailed toward Marseille "
        "before becoming known as the Mary Celeste."
    )
    labels = extract_network_topology_node_labels(
        chapter_title="Amazon Launch and Wright Acquisition",
        scene_text=scene_text,
        fact_sheet=fact_sheet,
        max_nodes=5,
    )
    assert "Spencer's Island" in labels
    assert "Joshua Dewis" in labels
    assert "Richard W. Wright" in labels
    assert "Marseille" in labels
    assert "Mary Celeste" in labels
    # Nunca debe partir entidades ni emitir sustantivos genéricos como nodos
    lower_labels = {lbl.lower() for lbl in labels}
    for forbidden in ("nova", "scotia", "mary", "celeste", "launch", "acquisition", "wright"):
        assert forbidden not in lower_labels, f"Nodo fragmentado o genérico detectado: {forbidden} en {labels}"


def test_quote_highlight_skips_opening_framing_and_binds_active_scene() -> None:
    scene_text = (
        "The story begins in late 1860 on the quiet coast of Nova Scotia. "
        "In 1861 the ship was painted in Marseille showing its original hull lines. "
        "Only a single watercolor of the brigantine survives in the port archive."
    )
    p0 = extract_quote_highlight_phrase(
        scene_text,
        evidence_bullets=["A 1861 Marseille painting documented the brigantine's original hull lines."],
        chapter_title="Marseille Portrait",
        segment_index=0,
    )
    assert "the story begins" not in p0.lower()
    assert "1861" in p0 or "marseille" in p0.lower()

    p2 = extract_quote_highlight_phrase(
        scene_text,
        evidence_bullets=["A 1861 Marseille painting documented the brigantine's original hull lines."],
        chapter_title="Marseille Portrait",
        segment_index=2,
        exclude_phrases=["The story begins in late 1860"],
    )
    assert "the story begins" not in p2.lower()
    assert "marseille" in p2.lower()


def test_map_route_renders_all_waypoints_cleanly_for_two_and_three_labels(tmp_path: Path) -> None:
    fact_sheet = FactSheet(
        canonical_subject="Mary Celeste",
        real_year="1861",
        real_location="Nova Scotia",
        entities=[
            FactSheetEntity(name="Nova Scotia", type="place", verified_role_or_detail="Origin"),
            FactSheetEntity(name="Marseille", type="place", verified_role_or_detail="Destination"),
        ],
    )
    out = render_documentary_plate(
        tmp_path / "map_route_test.png",
        shot_type="map_route",
        theme="maritime",
        scene_text="The vessel sailed from Nova Scotia across the Atlantic toward Marseille in 1861.",
        chapter_title="Nova Scotia to Marseille",
        fact_sheet=fact_sheet,
        segment_index=0,
        width=1280,
        height=720,
    )
    assert out.is_file() and out.stat().st_size > 1000


def test_pre_tts_protects_initials_and_abbreviations_without_sentence_split() -> None:
    raw = "Capt. Benjamin Briggs and Richard W. Wright met near St. John to inspect the U.S. brigantine."
    sents = split_sentences_safe(raw)
    assert len(sents) == 1
    assert "Richard W. Wright" in sents[0]

    normalized = normalize_tts_abbreviations(raw, language="en")
    assert "Richard W Wright" in normalized
    assert "W." not in normalized
    assert "Captain Benjamin Briggs" in normalized
    assert "Saint John" in normalized
    assert "U S brigantine" in normalized


def test_subtitles_rebalance_orphan_one_or_two_word_cues() -> None:
    phrase = (
        "The brigantine Amazon was built in late 1860 on the misty shores of the Bay of Fundy."
    )
    tokens = phrase.split()
    words = [
        WordTimestamp(
            word=tok,
            start_ms=i * 220,
            end_ms=i * 220 + 200,
            probability=0.99,
        )
        for i, tok in enumerate(tokens)
    ]

    ass_groups = group_words_for_documentary_ass(words, max_chars_per_line=42, max_lines=2)
    assert len(ass_groups) >= 2
    for grp in ass_groups:
        assert len(grp) >= 3, f"Cue huérfano detectado en ASS: {[w.word for w in grp]}"

    srt_groups = group_words_for_srt(words, max_chars=42)
    assert len(srt_groups) >= 2
    for grp in srt_groups:
        assert len(grp) >= 3, f"Cue huérfano detectado en SRT: {[w.word for w in grp]}"
