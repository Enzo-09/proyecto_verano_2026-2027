"""Tests de validación para los canales narrativos en español (`relatos_nocturnos_es` y `confesiones_venganza_es`)."""

from __future__ import annotations

import importlib
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.models import GeneratedBlockRecord
from src.providers.tts import TTSSynthesisResult, get_curated_tts_voices
from src.script_guards import validate_script_for_audio
from src.utils import load_channel_config
from src.visual_scenes import validate_visual_template_for_channel
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"

stage_script = importlib.import_module("src.stages.01_script")


def test_spanish_narrative_channels_validate_against_channel_config_and_preserve_legacy() -> None:
    relatos, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")
    assert relatos.channel_id == "relatos_nocturnos_es"
    assert relatos.name == "Relatos Nocturnos"
    assert relatos.language == "es"
    assert relatos.niche == "relatos_nocturnos_misterio"
    assert relatos.channel_mode == "relatos_nocturnos"
    assert relatos.source.type == "original"
    assert relatos.source.min_words == 3000
    assert relatos.source.min_score == 0
    assert relatos.llm.provider == "openai"
    assert relatos.llm.model is None
    assert relatos.llm.temperature == pytest.approx(0.75)
    assert relatos.llm.max_tokens == 4800
    assert relatos.tts.provider == "edge"
    assert relatos.tts.voice == "es-MX-JorgeNeural"
    assert relatos.tts.speed == pytest.approx(0.95)
    assert relatos.tts.voice_rotation == "fixed"
    assert relatos.visual.mode == "atmosphere"
    assert relatos.visual.resolution == "1920x1080"
    assert relatos.visual.fps == 30
    assert (REPO_ROOT / relatos.packaging.thumbnail_template).is_file()

    confesiones, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert confesiones.channel_id == "confesiones_venganza_es"
    assert confesiones.name == "Confesiones de Venganza"
    assert confesiones.language == "es"
    assert confesiones.niche == "confesiones_venganza_reddit"
    assert confesiones.channel_mode == "confesiones_venganza"
    assert confesiones.source.type == "original"
    assert confesiones.source.min_words == 2200
    assert confesiones.source.min_score == 0
    assert confesiones.llm.provider == "openai"
    assert confesiones.llm.model is None
    assert confesiones.llm.temperature == pytest.approx(0.78)
    assert confesiones.llm.max_tokens == 4200
    assert confesiones.tts.provider == "edge"
    assert confesiones.tts.voice == "es-CO-GonzaloNeural"
    assert confesiones.tts.speed == pytest.approx(1.02)
    assert confesiones.tts.voice_rotation == "fixed"
    assert confesiones.visual.mode == "atmosphere"
    assert confesiones.visual.resolution == "1920x1080"
    assert confesiones.visual.fps == 30
    assert (REPO_ROOT / confesiones.packaging.thumbnail_template).is_file()

    # Legacy intactos
    misterio, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")
    demo, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    assert misterio.channel_id == "misterio_es"
    assert demo.channel_id == "demo_en"


def test_mode_prompts_and_visual_registry_resolve_for_both_spanish_modes() -> None:
    for mode in ("relatos_nocturnos", "confesiones_venganza"):
        for base in (
            stage_script.PROMPT_FACT_CHECK,
            stage_script.PROMPT_OUTLINE,
            stage_script.PROMPT_BLOCK_WRITER,
            stage_script.PROMPT_SCRIPT_QA,
        ):
            resolved = stage_script._resolve_mode_prompt(PROMPTS_DIR, base, mode)
            assert mode in resolved
            assert (PROMPTS_DIR / resolved).is_file()

        validate_visual_template_for_channel(mode, "archival_landscape")


def test_perspective_qa_allows_first_person_and_listener_address_for_spanish_narrative_modes() -> None:
    confession_scene = (
        "Yo trabajé cinco años para ese jefe sin faltar un solo día, pero cuando me robó el ascenso "
        "frente a toda la oficina, decidí no gritar. Si alguna vez te subestimaron, vas a entender "
        "exactamente por qué guardé cada correo y cada contrato antes de presentar mi renuncia."
    )
    nocturnal_scene = (
        "Yo manejaba solo por la ruta cubierta de niebla bajo la luna llena cuando la radio se cortó. "
        "¿Alguna vez sentiste que alguien caminaba detrás de tu auto en mitad de la noche?"
    )

    assert validate_script_for_audio([confession_scene], channel_mode="confesiones_venganza") == []
    assert validate_script_for_audio([nocturnal_scene], channel_mode="relatos_nocturnos") == []

    for mode, text in (
        ("confesiones_venganza", confession_scene),
        ("relatos_nocturnos", nocturnal_scene),
    ):
        block = GeneratedBlockRecord(
            block_index=1,
            title="Inicio",
            purpose="hook_paradox",
            narration_text=text,
            updated_rolling_summary="Inicio del relato.",
            updated_active_props_and_setting="Oficina de noche.",
        )
        issues = stage_script.run_deterministic_qa([block], channel_mode=mode)
        assert issues == []


def test_curated_edge_spanish_voices_listed_and_previewable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected_voices = {
        "es-MX-JorgeNeural",
        "es-MX-DaliaNeural",
        "es-CO-GonzaloNeural",
        "es-ES-AlvaroNeural",
        "es-AR-TomasNeural",
    }
    curated_ids = {v["id"] for v in get_curated_tts_voices(provider="edge", language="es")}
    assert expected_voices.issubset(curated_ids)

    class _FakePreviewTTS:
        def synthesize(
            self,
            text: str,
            voice: str,
            output_path: Path,
            **_: object,
        ) -> TTSSynthesisResult:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return TTSSynthesisResult(
                output_wav=out,
                duration_ms=1200,
                cost_usd=0.0,
            )

    monkeypatch.setattr("src.web.api.build_tts_provider", lambda *args, **kwargs: _FakePreviewTTS())

    app = create_app(
        runs_dir=tmp_path / "runs",
        db_path=tmp_path / "app.db",
        channels_dir=REPO_ROOT / "channels",
        assets_dir=REPO_ROOT / "assets",
        templates_dir=REPO_ROOT / "templates",
        prompts_dir=PROMPTS_DIR,
        voice_preview_cache_dir=tmp_path / "previews",
        queues_dir=tmp_path / "queues",
    )
    with TestClient(app) as client:
        voices_resp = client.get("/api/tts/voices", params={"provider": "edge", "language": "es"})
        assert voices_resp.status_code == 200
        api_voice_ids = {v["id"] for v in voices_resp.json()["voices"]}
        assert expected_voices.issubset(api_voice_ids)

        for voice_id in sorted(expected_voices):
            preview_resp = client.post(
                "/api/tts/preview",
                json={
                    "provider": "edge",
                    "voice": voice_id,
                    "language": "es",
                    "speed": 1.0,
                },
            )
            assert preview_resp.status_code == 200, f"Preview failed for {voice_id}: {preview_resp.text}"
            data = preview_resp.json()
            assert data["url"].startswith("/api/tts/preview/")
            audio_resp = client.get(data["url"])
            assert audio_resp.status_code == 200
            assert len(audio_resp.content) > 0
