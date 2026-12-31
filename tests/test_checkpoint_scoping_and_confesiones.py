"""Tests unitarios para alcance de checkpoints (`stage_status.json`), diff explícito,
flag `--ignore-stale-checkpoint` y fixes de auditoría de `confesiones_venganza_es`.
"""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.checkpoints import (
    compute_stage_input_components,
    compute_stage_input_hash,
    diff_stage_input_components,
    format_stale_checkpoint_message,
    hash_input_components,
    record_stage_status,
)
from src.cli import app
from src.models import (
    AudioManifest,
    CastBible,
    JobRunConfig,
    Scene,
    SceneTiming,
    ScriptDocument,
    TimestampsDocument,
    WordTimestamp,
    save_json_model,
)
from src.script_guards import (
    detect_cast_bible_violations,
    detect_cross_genre_violations,
    detect_same_starter_monotony,
)
from src.utils import load_channel_config

PROMPTS_DIR = Path("prompts")


def _make_dummy_script(job_id: str, channel_id: str, language: str = "es") -> ScriptDocument:
    return ScriptDocument(
        job_id=job_id,
        channel_id=channel_id,
        title="Mi cuñada quiso quedarse con mi departamento",
        language=language,
        target_duration_sec=35,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El mensaje",
                narration_text=(
                    "El martes pasado mi cuñada Sofía me escribió por WhatsApp exigiendo las llaves "
                    "de mi departamento. Guardé cada recibo y llamé a mi hermano Carlos esa noche."
                ),
                visual_prompt="Dark minimalist urban apartment hallway at night",
                mood="tense",
                pause_after_ms=500,
            )
        ],
    )


def test_script_checkpoint_ignores_tts_audio_visual_packaging_and_raw_yaml_changes(
    tmp_path: Path,
) -> None:
    """Cambiar `tts`, `audio`, `visual`, `packaging` o el YAML crudo NO debe invalidar el hash de `script`."""
    cfg, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))
    tmp_prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS_DIR, tmp_prompts)
    tmp_channels = tmp_path / "channels"
    tmp_channels.mkdir()
    yaml_copy = tmp_channels / f"{cfg.channel_id}.yaml"
    shutil.copy2(Path("channels/confesiones_venganza_es.yaml"), yaml_copy)

    run_dir = tmp_path / "runs" / "20261230_901"
    run_dir.mkdir(parents=True)

    # Sembrar 00_job_config.json con overrides de audio/tts
    job_cfg = JobRunConfig(
        job_id="20261230_901",
        base_channel=cfg.channel_id,
        resolved_channel_config=cfg,
        custom_topic="Mi cuñada exigió las llaves",
        test_mode=True,
    )
    save_json_model(job_cfg, run_dir / "00_job_config.json")

    h_before = compute_stage_input_hash(
        "script",
        run_dir,
        cfg,
        test_mode=True,
        prompts_dir=tmp_prompts,
        channels_dir=tmp_channels,
    )

    # Mutar campos de tts, audio, visual, packaging y comentarios en el YAML en disco
    cfg_modified = cfg.model_copy(
        update={
            "tts": cfg.tts.model_copy(update={"voice": "es-MX-JorgeNeural", "speed": 0.92}),
            "audio": cfg.audio.model_copy(update={"ambient_db": -30.0, "enable_ducking": False}),
            "visual": cfg.visual.model_copy(update={"crossfade_sec": 2.5, "burn_subtitles": False}),
            "packaging": cfg.packaging.model_copy(update={"default_tags": ["tag_nuevo"]}),
        }
    )
    yaml_copy.write_text(yaml_copy.read_text(encoding="utf-8") + "\n# cambio de audio/render\n", encoding="utf-8")
    # También reescribir 00_job_config.json cambiando solo campos ajenos a script (pause_after_script, tts_provider)
    save_json_model(
        job_cfg.model_copy(
            update={
                "resolved_channel_config": cfg_modified,
                "pause_after_script": True,
                "tts_provider": "kokoro",
            }
        ),
        run_dir / "00_job_config.json",
    )

    h_after = compute_stage_input_hash(
        "script",
        run_dir,
        cfg_modified,
        test_mode=True,
        prompts_dir=tmp_prompts,
        channels_dir=tmp_channels,
    )
    assert h_after == h_before


def test_script_checkpoint_invalidates_only_on_relevant_config_or_channel_prompts(
    tmp_path: Path,
) -> None:
    """Cambiar `llm`, `script` o prompts del propio modo/idioma invalida; prompts de otros canales NO."""
    tmp_prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS_DIR, tmp_prompts)
    run_dir = tmp_path / "runs" / "20261230_902"
    run_dir.mkdir(parents=True)

    # 1) confesiones_venganza_es (es)
    cfg_conf, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))
    h_conf_base = compute_stage_input_hash("script", run_dir, cfg_conf, prompts_dir=tmp_prompts)

    # Editar prompt de OTRO canal (`sleep` y `archive` y `04_package`) NO cambia el hash de confesiones
    (tmp_prompts / "01a_outline_sleep.md").write_text("# changed sleep\n", encoding="utf-8")
    (tmp_prompts / "01a_outline_archive.md").write_text("# changed archive\n", encoding="utf-8")
    (tmp_prompts / "04_package_metadata.md").write_text("# changed packaging\n", encoding="utf-8")
    assert compute_stage_input_hash("script", run_dir, cfg_conf, prompts_dir=tmp_prompts) == h_conf_base

    # Editar `llm.temperature` SÍ cambia el hash
    cfg_temp = cfg_conf.model_copy(update={"llm": cfg_conf.llm.model_copy(update={"temperature": 0.55})})
    assert compute_stage_input_hash("script", run_dir, cfg_temp, prompts_dir=tmp_prompts) != h_conf_base

    # Editar prompt propio de confesiones SÍ cambia el hash
    p_conf = tmp_prompts / "01b_block_writer_confesiones_venganza.md"
    p_conf.write_text(p_conf.read_text(encoding="utf-8") + "\n# ajuste\n", encoding="utf-8")
    assert compute_stage_input_hash("script", run_dir, cfg_conf, prompts_dir=tmp_prompts) != h_conf_base

    # 2) archive_documentary (en): verificar que el bug `archive_documentary` vs `archive` quedó corregido
    #    y que prompts en `prompts/es/` NO afectan canales `en`.
    cfg_arch, _ = load_channel_config(Path("channels/horror_nosleep_en.yaml"))
    h_arch_base = compute_stage_input_hash("script", run_dir, cfg_arch, prompts_dir=tmp_prompts)
    (tmp_prompts / "es" / "01a_outline_archive.md").write_text("# changed es archive\n", encoding="utf-8")
    assert compute_stage_input_hash("script", run_dir, cfg_arch, prompts_dir=tmp_prompts) == h_arch_base

    (tmp_prompts / "01a_outline_archive.md").write_text("# changed en archive\n", encoding="utf-8")
    assert compute_stage_input_hash("script", run_dir, cfg_arch, prompts_dir=tmp_prompts) != h_arch_base

    # 3) sleep_history (en): verificar que `01a_outline_sleep.md` sí invalida `sleep_history`
    cfg_sleep, _ = load_channel_config(Path("channels/scifi_hfy_en.yaml"))
    h_sleep_base = compute_stage_input_hash("script", run_dir, cfg_sleep, prompts_dir=tmp_prompts)
    (tmp_prompts / "01a_outline_sleep.md").write_text("# changed en sleep 2\n", encoding="utf-8")
    assert compute_stage_input_hash("script", run_dir, cfg_sleep, prompts_dir=tmp_prompts) != h_sleep_base


def test_audio_stage_reports_explicit_diff_and_supports_ignore_stale_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`02_audio` imprime el diff exacto de claves/archivos y permite continuar con `ignore_stale_checkpoint=True`."""
    stage_audio = importlib.import_module("src.stages.02_audio")
    cfg, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))
    tmp_prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS_DIR, tmp_prompts)

    runs_dir = tmp_path / "runs"
    job_id = "20261230_903"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True)
    db_path = tmp_path / "test_ckpt.db"

    # Guardar 00_job_config.json con test_mode=True para verificar paridad de effective_test_mode
    save_json_model(
        JobRunConfig(
            job_id=job_id,
            base_channel=cfg.channel_id,
            resolved_channel_config=cfg,
            test_mode=True,
        ),
        run_dir / "00_job_config.json",
    )
    script = _make_dummy_script(job_id, cfg.channel_id, language=cfg.language)
    save_json_model(script, run_dir / "02_script.json")

    comps_before = compute_stage_input_components(
        "script", run_dir, cfg, test_mode=True, prompts_dir=tmp_prompts
    )
    hash_before = hash_input_components(comps_before)
    record_stage_status(
        run_dir,
        job_id=job_id,
        channel_id=cfg.channel_id,
        stage="script",
        status="completed",
        input_hash=hash_before,
        input_components=comps_before,
        output_files=["02_script.json"],
    )

    # Editar un prompt de confesiones -> checkpoint queda stale
    edited_prompt = tmp_prompts / "01a_outline_confesiones_venganza.md"
    edited_prompt.write_text(edited_prompt.read_text(encoding="utf-8") + "\n# tweak\n", encoding="utf-8")

    # 1) Sin `--ignore-stale-checkpoint`: debe fallar mostrando el diff exacto y ambos hashes
    with pytest.raises(RuntimeError) as exc_info:
        stage_audio.run_audio_stage(
            job_id,
            channel_cfg=cfg,
            test_mode=False,  # debe leer test_mode=True desde 00_job_config.json
            runs_dir=runs_dir,
            prompts_dir=tmp_prompts,
            db_path=db_path,
        )
    err_msg = str(exc_info.value)
    assert "hash guardado=" in err_msg
    assert "hash actual=" in err_msg
    assert hash_before[:12] in err_msg
    assert "MODIFICADO prompt:01a_outline_confesiones_venganza.md" in err_msg
    assert "--ignore-stale-checkpoint" in err_msg

    # 2) Con `ignore_stale_checkpoint=True` y `subtitles_only=True`: debe continuar sin error
    (run_dir / "03_voice_clean.wav").write_bytes(b"RIFF0000WAVEfmt ")
    (run_dir / "03_master.wav").write_bytes(b"RIFF0000WAVEfmt ")
    save_json_model(
        AudioManifest(
            voice_clean_path=str(run_dir / "03_voice_clean.wav"),
            master_audio_path=str(run_dir / "03_master.wav"),
            duration_sec=10.0,
            lufs_measured=-15.5,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=10000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    def _fake_aligner(_audio_path, language, **_kwargs):
        words = script.scenes[0].narration_text.split()
        step = max(100, 9000 // max(1, len(words)))
        return TimestampsDocument(
            language=language,
            words=[
                WordTimestamp(
                    word=w,
                    start_ms=i * step,
                    end_ms=(i + 1) * step - 10,
                    probability=0.99,
                )
                for i, w in enumerate(words)
            ],
        )

    monkeypatch.setattr(stage_audio, "run_subtitles_qa_gate", lambda *a, **k: None)

    res = stage_audio.run_audio_stage(
        job_id,
        channel_cfg=cfg,
        test_mode=False,
        subtitles_only=True,
        ignore_stale_checkpoint=True,
        runs_dir=runs_dir,
        prompts_dir=tmp_prompts,
        db_path=db_path,
        aligner=_fake_aligner,
    )
    assert res.subtitles_path.is_file()
    assert res.captions_srt_path.is_file()


def test_legacy_checkpoint_diff_message_explains_missing_components() -> None:
    diff = diff_stage_input_components(
        "script",
        stored_hash="a" * 64,
        stored_components={},
        current_hash="b" * 64,
        current_components={"config.llm": "c" * 64},
    )
    assert diff.is_different is True
    assert diff.legacy_without_components is True
    msg = format_stale_checkpoint_message(diff, next_stage="audio")
    assert "aaaaaaaaaaaa" in msg
    assert "bbbbbbbbbbbb" in msg
    assert "formato legado" in msg
    assert "--ignore-stale-checkpoint" in msg


@pytest.mark.parametrize("cmd", ["audio", "video", "package", "run"])
def test_cli_exposes_ignore_stale_checkpoint_flag(cmd: str) -> None:
    runner = CliRunner()
    res = runner.invoke(app, [cmd, "--help"], env={"COLUMNS": "160", "NO_COLOR": "1"})
    assert res.exit_code == 0, res.output
    assert "--ignore-stale-checkpoint" in res.output


def test_confesiones_audit_fixes_siglo_xxi_starter_monotony_and_cast_bible() -> None:
    """Verifica los 3 fixes de falsos positivos detectados en la auditoría de `confesiones_venganza_es`."""
    cfg, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))

    # 1) `forbidden_patterns` permite "siglo XXI" y bloquea "siglo XX" / "siglo XVI"
    assert (
        detect_cross_genre_violations(
            "En pleno siglo XXI nadie debería soportar un abuso así por WhatsApp.",
            forbidden_patterns=cfg.script.forbidden_patterns,
            forbidden_topics=cfg.script.forbidden_topics,
        )
        == []
    )
    hist_hits = detect_cross_genre_violations(
        "Aquello parecía sacado del siglo XIX y del siglo XX.",
        forbidden_patterns=cfg.script.forbidden_patterns,
        forbidden_topics=cfg.script.forbidden_topics,
    )
    assert hist_hits

    # 2) `starter_monotony` en español 1ª persona: variados con "Mi ..." / "Me ..." NO deben disparar error
    varied_first_person_es = (
        "Mi cuñada Sofía mandó un audio furioso al grupo familiar. "
        "Mi hermano Carlos no se atrevió a contradecirla delante de todos. "
        "Mi abogado revisó el contrato de alquiler esa misma tarde. "
        "Mi teléfono no dejó de vibrar durante toda la cena. "
        "Me levanté temprano al día siguiente para imprimir los comprobantes. "
        "Me escribió pidiendo disculpas cuando vio la notificación formal."
    )
    assert (
        detect_same_starter_monotony(
            varied_first_person_es,
            max_ratio=0.60,
            language="es",
        )
        == []
    )
    # Pero repetir el mismo bigrama ("Me quedé ...") 4 de 5 oraciones SÍ debe disparar violación
    monotonous_es = (
        "Me quedé mirando la pantalla sin decir nada. "
        "Me quedé quieto esperando su siguiente mensaje. "
        "Me quedé callado mientras leía el contrato. "
        "Me quedé pensando en cómo responderle. "
        "Al final envié el correo."
    )
    assert detect_same_starter_monotony(monotonous_es, max_ratio=0.60, language="es")

    # 3) `CastBible`: 3ª persona sobre antagonista ("Sofía estaba segura...") e instituciones ("Recursos Humanos",
    #    "Carta Documento") NO deben dar falsos positivos, mientras que contradicciones reales de 1ª persona SÍ.
    cb = CastBible(
        narrator_gender="male",
        narrator_role="propietario del departamento",
        antagonist_name="Sofía",
        antagonist_relation="cuñada",
        supporting_characters=["Carlos (mi hermano)"],
        core_asset_or_conflict="Yo soy el único dueño del departamento.",
        scene_beats=["Escena 1: Sofía exige las llaves."],
    )
    clean_text = (
        "Sofía estaba segura de que yo cedería sin pelear. "
        "Ella estaba convencida de que Carlos la apoyaría. "
        "Al día siguiente consulté en Recursos Humanos y envié una Carta Documento formal."
    )
    assert detect_cast_bible_violations(clean_text, cb) == []

    bad_text = "Yo estaba segura de que Roberto Méndez no diría nada y me sentí traicionada."
    bad_hits = detect_cast_bible_violations(bad_text, cb)
    kinds = {k for k, _ in bad_hits}
    assert "narrator_gender_contradiction" in kinds
    assert "undeclared_character_name" in kinds
