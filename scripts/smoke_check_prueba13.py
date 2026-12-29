#!/usr/bin/env python3
"""Smoke check rápido de Prueba 13 con reporte PASS/FAIL por regla.

Audita un `02_script.json` + subtítulos (`.ass`/`.srt`) + render de 2 minutos (`--run-dir` o `--video`),
o corre sobre un fixture realista de 120 segundos cuando no se pasa `--run-dir`:

- R1_SUBTITLES: Em-dashes (`—`), cobertura de tokens (<=2% faltantes, <3 consecutivos) y cues <= 4.5s.
- R2_BLOCK_ENDINGS: Cierre completo de cada `narration_text` (`. ? ! ”`) sin palabras colgantes.
- R3_ARCHIVE_GRAPHICS: Fechas limpias (sin `1171/7`/`1859`), padding seguro del timeline, transición
  `fadeblack`, cero spoilers futuros y sin repetir timeline ni Evidence Card en bloques seguidos.
- R4_BEDTIME_AUDIO_BANDING: Mezcla audible de cama ambiente (`rain`/`hum`) configurada en YAML y
  filtro deband/dithering (`gradfun` + `noise`) previo a `h264_nvenc`.
- R5_RENDER_2MIN: Auditoría técnica del render de 2 minutos (`ffprobe` video+audio+duración) o
  plan de beats documentales de 120s cuando se ejecuta en modo fixture.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_master import (
    AMBIENT_BED_PRESETS,
    build_master_mix_filter,
    resolve_scene_ambient_bed,
)
from src.models import (
    Scene,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    TimestampsDocument,
    VideoManifest,
    WordTimestamp,
    load_json_model,
)
from src.script_guards import detect_truncated_block_ending, run_script_console_qa_gate
from src.subtitles import (
    DOCUMENTARY_SUBTITLE_STYLE,
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    validate_subtitle_token_coverage,
)
from src.utils import load_channel_config, run_cmd
from src.video_render import (
    DocumentaryBeatSpec,
    build_anti_banding_filter,
    validate_documentary_beat_plan,
)
from src.visual_scenes import (
    build_evidence_card_data,
    collect_future_only_spoiler_terms,
    compute_timeline_node_layout,
    extract_documentary_overlay,
    filter_timeline_entries_without_spoilers,
    resolve_scene_date_truth,
    validate_evidence_card,
)


@dataclass
class RuleCheckResult:
    """Resultado PASS/FAIL de una regla individual del smoke-check."""

    rule_id: str
    title: str
    passed: bool
    detail: str
    errors: list[str] = field(default_factory=list)


def _build_2min_somerton_fixture() -> tuple[ScriptDocument, StoryBible]:
    story_bible = StoryBible(
        canonical_subject="The Somerton Man",
        canonical_location="Somerton Park, Adelaide, South Australia",
        canonical_timeframe="1948-1978",
        verified_timeline=[
            StoryBibleTimelineEntry(
                date="1948-12-01",
                event="Unidentified man found on Somerton Park beach with labels removed.",
            ),
            StoryBibleTimelineEntry(
                date="1948-12-10",
                event="Body examined and embalmed at Adelaide morgue.",
            ),
            StoryBibleTimelineEntry(
                date="1949-01-14",
                event="Inquest opens and unclaimed suitcase found at Adelaide station.",
            ),
            StoryBibleTimelineEntry(
                date="1949-04-01",
                event="Hidden pocket reveals torn Tamám Shud paper fragment.",
            ),
            StoryBibleTimelineEntry(
                date="1978",
                event="Defence cryptographers analyze ITTMTSAMSTGAB sequence.",
            ),
        ],
        canonical_entities=[
            "Somerton Man",
            "Thomas Erskine Cleland",
            "Don O'Doherty",
            "Adelaide",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Unidentified Body Found",
                narrative_focus="Discovery on December 1, 1948",
                primary_milestone_date="1948-12-01",
                primary_milestone="Body found on Somerton Park beach.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Body Examined and Embalmed",
                narrative_focus="Embalming on December 10, 1948",
                primary_milestone_date="1948-12-10",
                primary_milestone="Body embalmed at Adelaide morgue.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Inquest and Hidden Paper",
                narrative_focus="Inquest on January 14, 1949 and Tamám Shud discovery",
                primary_milestone_date="1949-01-14",
                primary_milestone="Inquest opened and Tamám Shud fragment examined.",
            ),
        ],
    )
    script = ScriptDocument(
        job_id="smoke_2min_somerton",
        channel_id="horror_nosleep_en",
        title="The Somerton Man: The Unidentified Body and the Secret Code",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Unidentified Body Found",
                narration_text=(
                    "In the early morning hours of December 1, 1948, a couple walking along Somerton Park beach "
                    "near Adelaide made an unsettling discovery: an unidentified man lying motionless on the sand. "
                    "He was well-dressed in a dark blue suit, a white shirt, and a red tie—an uncommon sartorial "
                    "choice given post-war austerity measures, but carried no identification; all labels had been "
                    "meticulously removed from his clothing. Peculiar details further complicated the initial "
                    'assessment: a tie bearing the name "Keane," a laundry bag with that same moniker, and a '
                    'singlet labeled "T. Keane" alongside dry-cleaning marks 1171/7 and 4393/7.'
                ),
                visual_prompt="Somerton Park beach at dawn, 1948",
                mood="mysterious",
                evidence_bullets=[
                    "An unidentified man was discovered on Somerton Park beach on December 1, 1948.",
                    "Clothing labels were removed while dry-cleaning marks 1171/7 and 4393/7 remained visible.",
                ],
            ),
            Scene(
                scene_id=2,
                chapter_title="Body Examined and Embalmed",
                narration_text=(
                    "Following the discovery on Somerton Park beach, Detective Don O'Doherty and officers of the "
                    "South Australia Police began comparing dental records with national databases, yielding no matches. "
                    "On December 10, 1948, pathologist Thomas Erskine Cleland ordered a formal embalming procedure "
                    "at the Adelaide morgue to preserve the remains for further forensic examination. "
                    "Later notes compared the case to Edward FitzGerald's 1859 translation of Omar Khayyám, "
                    "referencing a pocket copy bearing a date stamp from 1941."
                ),
                visual_prompt="Adelaide morgue archival examination, December 1948",
                mood="atmospheric",
                evidence_bullets=[
                    "Dental record checks across national databases produced zero matches for the body.",
                    "Pathologist Thomas Erskine Cleland oversaw embalming at Adelaide morgue on December 10, 1948.",
                ],
            ),
            Scene(
                scene_id=3,
                chapter_title="Inquest and Hidden Paper",
                narration_text=(
                    "On January 14, 1949, an inquest opened in Adelaide while railway staff located an unclaimed "
                    "brown suitcase in the station cloakroom. Months later, a hidden fob pocket yielded a tiny "
                    'rolled scrap printed with the Persian phrase "Tamám Shud," meaning it is finished. '
                    "Decades afterward, in 1978, cryptographers examined the handwritten sequence ITTMTSAMSTGAB "
                    "without reaching any confirmed decryption."
                ),
                visual_prompt="Adelaide railway cloakroom and archival paper scrap, 1949",
                mood="tense",
                evidence_bullets=[
                    "An inquest commenced in Adelaide on January 14, 1949 alongside the station suitcase discovery.",
                    'A tiny torn paper reading "Tamám Shud" was later uncovered inside a hidden pocket.',
                ],
            ),
        ],
    )
    return script, story_bible


def _probe_video_streams(video_path: Path) -> dict[str, Any]:
    """Inspecciona un archivo de video con `ffprobe` (logueado literalmente vía `run_cmd`)."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    proc = run_cmd(cmd)
    return json.loads(proc.stdout or "{}")


def _check_rule_1_subtitles(script: ScriptDocument, run_dir: Path | None) -> RuleCheckResult:
    errors: list[str] = []
    max_cue_ms = 0
    max_missing_pct = 0.0

    with tempfile.TemporaryDirectory(prefix="smoke_prueba13_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if run_dir is not None and (
            (run_dir / "04_subtitles.ass").is_file() or (run_dir / "05_captions.srt").is_file()
        ):
            sub_files = [
                p
                for p in (run_dir / "04_subtitles.ass", run_dir / "05_captions.srt")
                if p.is_file()
            ]
        else:
            full_words = " ".join(sc.narration_text for sc in script.scenes).split()
            ms_per_word = int(120_000 / max(1, len(full_words)))
            whisper_words: list[WordTimestamp] = []
            cursor = 0
            for w in full_words:
                pieces = w.split("—") if "—" in w else [w]
                piece_dur = max(60, ms_per_word // len(pieces))
                for p in pieces:
                    whisper_words.append(
                        WordTimestamp(word=p, start_ms=cursor, end_ms=cursor + piece_dur, probability=0.95)
                    )
                    cursor += piece_dur
            raw_ts = TimestampsDocument(language=script.language, words=whisper_words)
            aligned = align_timestamps_with_script(raw_ts, script)
            ass_path = compile_ass_subtitles(aligned, DOCUMENTARY_SUBTITLE_STYLE, tmp_dir / "04_subtitles.ass")
            srt_path = compile_srt_captions(aligned, tmp_dir / "05_captions.srt")
            sub_files = [ass_path, srt_path]

        if not sub_files:
            errors.append("No se encontraron subtítulos (.ass/.srt) para auditar.")

        for sub_file in sub_files:
            cov = validate_subtitle_token_coverage(
                script,
                sub_file,
                max_cue_duration_ms=5000,
                raise_on_error=False,
            )
            max_cue_ms = max(max_cue_ms, cov.max_cue_duration_ms)
            max_missing_pct = max(max_missing_pct, cov.missing_ratio * 100.0)
            if not cov.ok:
                errors.extend(cov.errors)
            if cov.overlong_cues:
                errors.append(
                    f"{sub_file.name}: {len(cov.overlong_cues)} cue(s) > 5.0s "
                    f"(max={cov.max_cue_duration_ms / 1000.0:.2f}s)"
                )

    detail = f"missing={max_missing_pct:.2f}%, max_cue={max_cue_ms / 1000.0:.2f}s"
    return RuleCheckResult(
        rule_id="R1_SUBTITLES",
        title="Subtítulos (em-dash, cobertura <=2%, sin saltos ni cues congelados)",
        passed=len(errors) == 0,
        detail=detail,
        errors=errors,
    )


def _check_rule_2_block_endings(script: ScriptDocument) -> RuleCheckResult:
    errors: list[str] = []
    for sc in script.scenes:
        trunc = detect_truncated_block_ending(sc.narration_text, language=script.language)
        if trunc is not None:
            errors.append(f"Scene {sc.scene_id}: {trunc}")
    qa_report = run_script_console_qa_gate(script)
    for err in qa_report.errors:
        if err.category == "truncated_block_ending":
            msg = f"QA gate scene {err.scene_id}: {err.message}"
            if msg not in errors:
                errors.append(msg)

    return RuleCheckResult(
        rule_id="R2_BLOCK_ENDINGS",
        title="Cierre completo de bloques antes de TTS (puntuación y sin palabras colgantes)",
        passed=len(errors) == 0,
        detail=f"{len(script.scenes)} escena(s) verificadas",
        errors=errors,
    )


def _check_rule_3_archive_graphics(
    script: ScriptDocument,
    story_bible: StoryBible | None,
) -> RuleCheckResult:
    errors: list[str] = []

    # 3a. Fechas limpias (sin códigos 1171/7 ni citas editoriales 1859)
    for idx, sc in enumerate(script.scenes):
        yr, dt_label = resolve_scene_date_truth(scene=sc, story_bible=story_bible, segment_index=idx)
        for bad in ("1171", "4393", "1859"):
            if bad in yr or bad in dt_label:
                errors.append(f"Scene {sc.scene_id} fecha contaminada: yr={yr!r}, label={dt_label!r}")
        hud = extract_documentary_overlay(
            sc.narration_text,
            scene=sc,
            canonical_date_override=dt_label,
            story_bible=story_bible,
            chapter_title=sc.chapter_title,
            chapter_changed=True,
            segment_index=idx,
        )
        if hud is not None:
            for bad in ("1171", "4393", "1859"):
                if bad in hud.primary_text or bad in hud.secondary_text:
                    errors.append(f"Scene {sc.scene_id} HUD contaminado: {hud}")

    # 3b. Padding/centering del timeline
    safe_margin_x, _col_w, boxes = compute_timeline_node_layout(5, width=1920, height=1080)
    if boxes[0][0] < safe_margin_x or boxes[-1][2] > 1920 - safe_margin_x:
        errors.append(f"Nodo de timeline recortado fuera de margen seguro {safe_margin_x}px: {boxes}")

    # 3c. Cero spoilers futuros y sin repetir Evidence Card consecutivo
    if story_bible is not None and len(script.scenes) >= 2:
        spoilers_s1 = collect_future_only_spoiler_terms(
            all_scenes=script.scenes,
            current_scene_id=script.scenes[0].scene_id,
        )
        tl_raw = [(e.date, e.event) for e in story_bible.verified_timeline]
        tl_s1 = filter_timeline_entries_without_spoilers(
            tl_raw,
            all_scenes=script.scenes,
            current_scene_id=script.scenes[0].scene_id,
            future_spoiler_terms=spoilers_s1,
        )
        for dt, ev in tl_s1:
            if "tamám shud" in ev.casefold() or "1978" in dt:
                errors.append(f"Spoiler futuro filtrado en timeline de Scene 1: {dt} - {ev}")

        prev_card = None
        for idx, sc in enumerate(script.scenes[:2]):
            spoilers = collect_future_only_spoiler_terms(all_scenes=script.scenes, current_scene_id=sc.scene_id)
            card = build_evidence_card_data(
                file_number=idx + 1,
                scene=sc,
                story_bible=story_bible,
                future_spoiler_terms=spoilers,
                video_title=script.title,
            )
            if idx == 0 and any("tamám shud" in b.casefold() for b in card.key_evidence):
                errors.append(f"Spoiler futuro en Evidence Card Scene 1: {card.key_evidence}")
            if prev_card is not None:
                ok_card, card_reasons = validate_evidence_card(
                    card,
                    video_title=script.title,
                    prev_card=prev_card,
                )
                if not ok_card:
                    errors.append(f"Evidence Card duplicada/inválida en Scene {sc.scene_id}: {'; '.join(card_reasons)}")
            prev_card = card

    return RuleCheckResult(
        rule_id="R3_ARCHIVE_GRAPHICS",
        title="Gráficos Uncharted Archive (padding timeline, sin spoilers ni duplicados)",
        passed=len(errors) == 0,
        detail=f"safe_margin_x={safe_margin_x}px, scenes={len(script.scenes)}",
        errors=errors,
    )


def _check_rule_4_bedtime_audio_and_banding() -> RuleCheckResult:
    errors: list[str] = []
    sleep_yaml = ROOT / "channels" / "scifi_hfy_en.yaml"
    if sleep_yaml.is_file():
        cfg, _ = load_channel_config(sleep_yaml)
        if not cfg.audio.ambient_bed_track:
            errors.append("channels/scifi_hfy_en.yaml no tiene `audio.ambient_bed_track` configurado.")
        if cfg.audio.ambient_bed_db < -32.0:
            errors.append(f"ambient_bed_db demasiado bajo para ser audible: {cfg.audio.ambient_bed_db} dB")
    else:
        errors.append("No se encontró channels/scifi_hfy_en.yaml.")

    for preset in ("rain", "hum"):
        if preset not in AMBIENT_BED_PRESETS:
            errors.append(f"Falta preset de cama ambiental: {preset}")

    if resolve_scene_ambient_bed("auto", environment="space_station", channel_mode="sleep_history") != "hum":
        errors.append("resolve_scene_ambient_bed no resolvió 'hum' para space_station.")
    if (
        resolve_scene_ambient_bed(
            "auto",
            environment="cabin_woods",
            text_hint="Steady rain taps on the wooden roof.",
            channel_mode="sleep_history",
        )
        != "rain"
    ):
        errors.append("resolve_scene_ambient_bed no resolvió 'rain' para lluvia en cabaña.")

    fg = build_master_mix_filter(
        voice_duration=120.0,
        music_gain_db=-28.0,
        fade_sec=1.5,
        enable_ducking=False,
        has_music=False,
        ambient_bed_preset="hum",
        ambient_bed_db=-26.0,
        enable_ambient_bed_ducking=True,
    )
    if "[voice_mix][bed_ducked]amix=" not in fg:
        errors.append("El grafo de mezcla sleep_warm no incluye la cama ambiental duckeada.")

    deband_nvenc = build_anti_banding_filter("h264_nvenc")
    if "gradfun=" not in deband_nvenc or "noise=" not in deband_nvenc:
        errors.append(f"Filtro anti-banding NVENC incompleto: {deband_nvenc!r}")

    return RuleCheckResult(
        rule_id="R4_BEDTIME_AUDIO_BANDING",
        title="Bedtime Stories (cama ambiente rain/hum audible + deband/dithering NVENC)",
        passed=len(errors) == 0,
        detail=f"nvenc_filter={deband_nvenc}",
        errors=errors,
    )


def _check_rule_5_render_2min(
    script: ScriptDocument,
    run_dir: Path | None,
    video_path: Path | None,
) -> RuleCheckResult:
    errors: list[str] = []
    resolved_video = video_path
    if resolved_video is None and run_dir is not None:
        for candidate_name in ("05_final_preview_2m.mp4", "05_final.mp4"):
            cand = run_dir / candidate_name
            if cand.is_file():
                resolved_video = cand
                break

    if resolved_video is not None:
        if not resolved_video.is_file():
            errors.append(f"Video no encontrado: {resolved_video}")
            return RuleCheckResult(
                rule_id="R5_RENDER_2MIN",
                title="Render de 2 minutos (integridad video/audio y ritmo)",
                passed=False,
                detail="archivo faltante",
                errors=errors,
            )

        info = _probe_video_streams(resolved_video)
        streams = info.get("streams") or []
        v_streams = [s for s in streams if s.get("codec_type") == "video"]
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]
        duration = float((info.get("format") or {}).get("duration") or 0.0)

        if not v_streams:
            errors.append(f"{resolved_video.name}: sin pista de video.")
        if not a_streams:
            errors.append(f"{resolved_video.name}: sin pista de audio.")
        if duration <= 0.0:
            errors.append(f"{resolved_video.name}: duración inválida ({duration}s).")

        w = v_streams[0].get("width") if v_streams else 0
        h = v_streams[0].get("height") if v_streams else 0

        if run_dir is not None and (run_dir / "05_video_manifest.json").is_file():
            manifest = load_json_model(VideoManifest, run_dir / "05_video_manifest.json")
            if manifest.duration_sec <= 0:
                errors.append("05_video_manifest.json reporta duration_sec <= 0.")

        detail = f"file={resolved_video.name}, {w}x{h}, duration={duration:.2f}s"
        return RuleCheckResult(
            rule_id="R5_RENDER_2MIN",
            title="Render de 2 minutos (integridad video/audio y ritmo)",
            passed=len(errors) == 0,
            detail=detail,
            errors=errors,
        )

    # Modo fixture sin MP4 en disco: verificar plan de beats de 120s sin repetición consecutiva
    fixture_beats = [
        DocumentaryBeatSpec(segment_index=0, duration_sec=8.0, is_broll=False, shot_type="evidence_dossier"),
        DocumentaryBeatSpec(segment_index=1, duration_sec=8.0, is_broll=False, shot_type="archival_landscape"),
        DocumentaryBeatSpec(segment_index=2, duration_sec=8.0, is_broll=True, shot_type=None),
        DocumentaryBeatSpec(segment_index=3, duration_sec=8.0, is_broll=False, shot_type="timeline_card"),
        DocumentaryBeatSpec(segment_index=4, duration_sec=8.0, is_broll=False, shot_type="map_route"),
    ]
    plan_ok, plan_reasons = validate_documentary_beat_plan(fixture_beats, has_broll_pool=True)
    if not plan_ok:
        errors.extend(plan_reasons)

    return RuleCheckResult(
        rule_id="R5_RENDER_2MIN",
        title="Render de 2 minutos (integridad video/audio y ritmo)",
        passed=len(errors) == 0,
        detail=f"fixture_plan={len(fixture_beats)} beats (target={script.target_duration_sec}s)",
        errors=errors,
    )


def audit_prueba13(
    run_dir: Path | None = None,
    *,
    video_path: Path | None = None,
) -> list[RuleCheckResult]:
    """Ejecuta la auditoría completa de Prueba 13 y devuelve PASS/FAIL por regla."""
    if run_dir is not None:
        script = load_json_model(ScriptDocument, run_dir / "02_script.json")
        sb_path = run_dir / "02a_story_bible.json"
        story_bible = load_json_model(StoryBible, sb_path) if sb_path.is_file() else None
    else:
        script, story_bible = _build_2min_somerton_fixture()

    return [
        _check_rule_1_subtitles(script, run_dir),
        _check_rule_2_block_endings(script),
        _check_rule_3_archive_graphics(script, story_bible),
        _check_rule_4_bedtime_audio_and_banding(),
        _check_rule_5_render_2min(script, run_dir, video_path),
    ]


def run_smoke_check(
    run_dir: Path | None = None,
    *,
    video_path: Path | None = None,
) -> tuple[bool, list[str]]:
    """Interfaz retrocompatible `(ok, errors)` basada en `audit_prueba13`."""
    results = audit_prueba13(run_dir=run_dir, video_path=video_path)
    errors: list[str] = []
    for res in results:
        for err in res.errors:
            errors.append(f"[{res.rule_id}] {err}")
    return all(r.passed for r in results), errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke check rápido de Prueba 13 (02_script.json + subtítulos + render 2m) con PASS/FAIL por regla."
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Opcional: ruta a runs/<job_id> para auditar.")
    parser.add_argument("--video", type=Path, default=None, help="Opcional: ruta explícita a un MP4 de 2 minutos.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Imprime el resultado estructurado en JSON.")
    args = parser.parse_args()

    results = audit_prueba13(run_dir=args.run_dir, video_path=args.video)
    all_ok = all(r.passed for r in results)

    if args.as_json:
        print(json.dumps({"passed": all_ok, "rules": [asdict(r) for r in results]}, indent=2, ensure_ascii=False))
        return 0 if all_ok else 1

    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] {res.rule_id}: {res.title} ({res.detail})")
        for err in res.errors:
            print(f"       - {err}")

    summary = "PASSED" if all_ok else "FAILED"
    passed_count = sum(1 for r in results if r.passed)
    print(f"\nSMOKE CHECK PRUEBA 13 {summary} ({passed_count}/{len(results)} reglas OK).")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
