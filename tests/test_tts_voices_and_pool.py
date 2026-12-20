"""Tests para catálogo curado de voces TTS, preview con speed y pool de narradores."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.db import init_db
from src.models import ChannelConfig, JobRunConfig, TTSConfig, load_json_model
from src.providers.tts import get_curated_tts_voices
from src.utils import JOB_CONFIG_FILENAME, load_channel_config, load_effective_channel_config
from src.web.api import create_app
from src.web.worker import StudioWorker


def _make_base_channel_dict(
    *,
    channel_id: str = "mystery_pool",
    voice: str = "en-US-ChristopherNeural",
    voice_pool: list[str] | None = None,
    voice_rotation: str = "fixed",
) -> dict[str, Any]:
    tts: dict[str, Any] = {
        "provider": "edge",
        "voice": voice,
        "speed": 0.95,
    }
    if voice_pool is not None:
        tts["voice_pool"] = voice_pool
    if voice_rotation != "fixed":
        tts["voice_rotation"] = voice_rotation
    return {
        "channel_id": channel_id,
        "name": "Mystery Pool Channel",
        "language": "en",
        "niche": "mystery_narrated",
        "source": {
            "type": "original",
            "subreddits": [],
            "min_score": 0,
            "min_words": 1000,
            "max_age_days": None,
        },
        "llm": {
            "provider": "ollama",
            "model": None,
            "temperature": 0.7,
            "max_tokens": 4096,
        },
        "tts": tts,
        "audio": {
            "ambient_track": None,
            "ambient_db": -24.0,
            "target_lufs": -16.0,
        },
        "visual": {
            "mode": "atmosphere",
            "resolution": "1920x1080",
            "fps": 30,
            "enable_subtitles": True,
            "subtitle_style": "clean_bottom",
            "image_provider": None,
        },
        "packaging": {
            "thumbnail_template": "templates/thumbnails/mystery_editorial.html",
            "brand_colors": ["#0B1120", "#F59E0B"],
            "default_tags": ["mystery"],
        },
    }


class _NoopWorker(StudioWorker):
    """Worker de prueba que registra jobs en SQLite sin lanzar subprocesos."""

    async def start(self) -> None:
        init_db(self.db_path)

    async def stop(self) -> None:
        return None


def _make_test_client(tmp_path: Path, channel_dicts: list[dict[str, Any]]) -> tuple[TestClient, Path, Path, Path]:
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    assets_dir = tmp_path / "assets"
    prompts_dir = tmp_path / "prompts"
    templates_dir = tmp_path / "templates"
    queues_dir = tmp_path / "queues"
    preview_cache_dir = tmp_path / "preview_cache"
    db_path = tmp_path / "test_tts.db"

    for d in (runs_dir, channels_dir, assets_dir, prompts_dir, templates_dir, queues_dir, preview_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    for cfg in channel_dicts:
        slug = cfg["channel_id"]
        (channels_dir / f"{slug}.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    init_db(db_path)

    worker = _NoopWorker(
        runs_dir=runs_dir,
        db_path=db_path,
    )
    app = create_app(
        runs_dir=runs_dir,
        db_path=db_path,
        channels_dir=channels_dir,
        templates_dir=templates_dir,
        assets_dir=assets_dir,
        prompts_dir=prompts_dir,
        queues_dir=queues_dir,
        voice_preview_cache_dir=preview_cache_dir,
        web_dist_dir=tmp_path / "no_dist",
        worker=worker,
    )
    return TestClient(app), runs_dir, db_path, preview_cache_dir


def test_tts_config_voice_pool_and_rotation_validation_and_contracts_sync() -> None:
    # Defaults retrocompatibles
    default_cfg = ChannelConfig.model_validate(_make_base_channel_dict())
    assert default_cfg.tts.voice_pool == []
    assert default_cfg.tts.voice_rotation == "fixed"

    # Pool válido de 3 voces
    pool_cfg = ChannelConfig.model_validate(
        _make_base_channel_dict(
            voice_pool=[
                "en-US-ChristopherNeural",
                "en-GB-RyanNeural",
                "en-US-SteffanNeural",
            ],
            voice_rotation="round_robin",
        )
    )
    assert len(pool_cfg.tts.voice_pool) == 3
    assert pool_cfg.tts.voice_rotation == "round_robin"

    # Rechaza > 3 voces
    with pytest.raises(ValidationError):
        TTSConfig(
            provider="edge",
            voice="en-US-ChristopherNeural",
            voice_pool=["v1", "v2", "v3", "v4"],
            voice_rotation="round_robin",
        )

    # Rechaza voces duplicadas
    with pytest.raises(ValidationError):
        TTSConfig(
            provider="edge",
            voice="en-US-ChristopherNeural",
            voice_pool=["en-US-ChristopherNeural", "en-US-ChristopherNeural"],
            voice_rotation="round_robin",
        )

    # Rechaza string en blanco y modo inválido
    with pytest.raises(ValidationError):
        TTSConfig(provider="edge", voice="en-US-ChristopherNeural", voice_pool=["   "])
    with pytest.raises(ValidationError):
        TTSConfig(provider="edge", voice="en-US-ChristopherNeural", voice_rotation="invalid")  # type: ignore[arg-type]

    # extra="forbid" sigue activo
    with pytest.raises(ValidationError):
        TTSConfig(provider="edge", voice="en-US-ChristopherNeural", unknown_field=True)  # type: ignore[call-arg]

    # Todos los canales YAML existentes en el repo siguen validando sin cambios
    for yaml_path in sorted(Path("channels").glob("*.yaml")):
        cfg, _ = load_channel_config(yaml_path, channels_dir="channels")
        assert cfg.tts.voice_rotation in {"fixed", "round_robin", "random"}
        assert isinstance(cfg.tts.voice_pool, list)

    # Sincronización con CONTRACTS.md
    contracts_text = Path("CONTRACTS.md").read_text(encoding="utf-8")
    assert "`voice_pool`" in contracts_text
    assert "`voice_rotation`" in contracts_text


def test_get_tts_voices_endpoint_curated_catalog_and_filters(tmp_path: Path) -> None:
    client, _, _, _ = _make_test_client(tmp_path, [_make_base_channel_dict()])

    with client:
        all_resp = client.get("/api/tts/voices")
        assert all_resp.status_code == 200
        all_data = all_resp.json()
        assert all_data["count"] == len(all_data["voices"])
        assert all_data["count"] >= 21

        required_fields = {"id", "label", "provider", "language", "accent", "gender", "style"}
        for item in all_data["voices"]:
            assert required_fields.issubset(item.keys())
            assert all(isinstance(item[f], str) and item[f].strip() for f in required_fields)

        # Edge EN
        edge_en_resp = client.get("/api/tts/voices", params={"provider": "edge", "language": "en"})
        assert edge_en_resp.status_code == 200
        edge_en_ids = {v["id"] for v in edge_en_resp.json()["voices"]}
        expected_edge_en = {
            "en-US-ChristopherNeural",
            "en-US-AndrewMultilingualNeural",
            "en-US-AndrewNeural",
            "en-US-SteffanNeural",
            "en-GB-RyanNeural",
            "en-GB-ThomasNeural",
            "en-AU-WilliamNeural",
            "en-US-AvaMultilingualNeural",
            "en-GB-SoniaNeural",
            "en-US-BrianNeural",
        }
        assert expected_edge_en.issubset(edge_en_ids)

        # Edge ES (también acepta locale como es-AR)
        edge_es_resp = client.get("/api/tts/voices", params={"provider": "edge", "language": "es-AR"})
        assert edge_es_resp.status_code == 200
        edge_es_ids = {v["id"] for v in edge_es_resp.json()["voices"]}
        expected_edge_es = {
            "es-ES-AlvaroNeural",
            "es-AR-TomasNeural",
            "es-MX-JorgeNeural",
            "es-CO-GonzaloNeural",
            "es-ES-ElviraNeural",
        }
        assert expected_edge_es.issubset(edge_es_ids)

        # Kokoro EN
        kokoro_en_resp = client.get("/api/tts/voices", params={"provider": "kokoro", "language": "en"})
        assert kokoro_en_resp.status_code == 200
        kokoro_en_ids = {v["id"] for v in kokoro_en_resp.json()["voices"]}
        expected_kokoro_en = {
            "bm_george",
            "bm_lewis",
            "am_michael",
            "am_adam",
            "af_heart",
            "bf_emma",
        }
        assert expected_kokoro_en.issubset(kokoro_en_ids)


def test_kokoro_curated_voices_validated_against_voices_bin(tmp_path: Path) -> None:
    fake_cache = tmp_path / "kokoro_cache"
    fake_cache.mkdir(parents=True, exist_ok=True)
    # Simular un voices-v1.0.bin que solo contiene 2 voces (evitar sufijo .npz)
    with (fake_cache / "voices-v1.0.bin").open("wb") as fh:
        np.savez(
            fh,
            bm_george=np.zeros((1,), dtype=np.float32),
            am_michael=np.zeros((1,), dtype=np.float32),
        )

    voices = get_curated_tts_voices(provider="kokoro", language="en", kokoro_cache_dir=fake_cache)
    ids = [v["id"] for v in voices]
    assert ids == ["bm_george", "am_michael"]


def test_round_robin_and_fixed_voice_resolution_saved_in_job_config(tmp_path: Path) -> None:
    rr_channel = _make_base_channel_dict(
        channel_id="rr_channel",
        voice="en-US-ChristopherNeural",
        voice_pool=[
            "en-US-ChristopherNeural",
            "en-GB-RyanNeural",
            "en-US-SteffanNeural",
        ],
        voice_rotation="round_robin",
    )
    fixed_channel = _make_base_channel_dict(
        channel_id="fixed_channel",
        voice="en-GB-ThomasNeural",
        voice_pool=["en-US-ChristopherNeural", "en-GB-RyanNeural"],
        voice_rotation="fixed",
    )

    client, runs_dir, _, _ = _make_test_client(tmp_path, [rr_channel, fixed_channel])

    with client:
        # 1. Fixed siempre usa la voz principal aunque voice_pool tenga elementos
        for _ in range(2):
            resp = client.post(
                "/api/jobs/create",
                json={
                    "base_channel": "fixed_channel",
                    "source_mode": "original",
                    "overrides": {},
                    "test_mode": True,
                    "pause_after_script": False,
                },
            )
            assert resp.status_code == 201, resp.text
            job_id = resp.json()["job_id"]
            cfg = load_json_model(JobRunConfig, runs_dir / job_id / JOB_CONFIG_FILENAME)
            assert cfg.resolved_channel_config.tts.voice == "en-GB-ThomasNeural"

        # 2. Round-Robin vía /api/jobs/create rota determinísticamente v1 -> v2 -> v3 -> v1
        created_voices: list[str] = []
        created_job_ids: list[str] = []
        for _ in range(4):
            resp = client.post(
                "/api/jobs/create",
                json={
                    "base_channel": "rr_channel",
                    "source_mode": "original",
                    "overrides": {},
                    "test_mode": True,
                    "pause_after_script": False,
                },
            )
            assert resp.status_code == 201, resp.text
            job_id = resp.json()["job_id"]
            created_job_ids.append(job_id)
            cfg = load_json_model(JobRunConfig, runs_dir / job_id / JOB_CONFIG_FILENAME)
            created_voices.append(cfg.resolved_channel_config.tts.voice)

        assert created_voices == [
            "en-US-ChristopherNeural",
            "en-GB-RyanNeural",
            "en-US-SteffanNeural",
            "en-US-ChristopherNeural",
        ]

        # Releer con load_effective_channel_config (como hace 02_audio.py) devuelve la misma voz fijada
        eff_cfg, _ = load_effective_channel_config(
            runs_dir / created_job_ids[1],
            "rr_channel",
            channels_dir=tmp_path / "channels",
        )
        assert eff_cfg.tts.voice == "en-GB-RyanNeural"

        # 3. Override explícito de tts.voice tiene prioridad sobre la rotación
        override_resp = client.post(
            "/api/jobs/create",
            json={
                "base_channel": "rr_channel",
                "source_mode": "original",
                "overrides": {"tts.voice": "en-AU-WilliamNeural"},
                "test_mode": True,
                "pause_after_script": False,
            },
        )
        assert override_resp.status_code == 201, override_resp.text
        override_cfg = load_json_model(
            JobRunConfig,
            runs_dir / override_resp.json()["job_id"] / JOB_CONFIG_FILENAME,
        )
        assert override_cfg.resolved_channel_config.tts.voice == "en-AU-WilliamNeural"

        # 4. Round-Robin en /api/batches/run asigna voces consecutivas a cada job del lote
        batch_resp = client.post(
            "/api/batches/run",
            json={
                "items": [
                    {
                        "base_channel": "rr_channel",
                        "count": 3,
                        "source_mode": "original",
                        "overrides": {},
                        "test_mode": True,
                        "pause_after_script": False,
                    }
                ],
                "round_robin": True,
            },
        )
        assert batch_resp.status_code == 201, batch_resp.text
        batch_job_ids = batch_resp.json()["job_ids"]
        assert len(batch_job_ids) == 3
        batch_voices = [
            load_json_model(JobRunConfig, runs_dir / jid / JOB_CONFIG_FILENAME).resolved_channel_config.tts.voice
            for jid in batch_job_ids
        ]
        assert len(set(batch_voices)) == 3


def test_tts_preview_uses_form_provider_voice_and_speed_without_saving_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _, _ = _make_test_client(tmp_path, [_make_base_channel_dict(voice="en-US-ChristopherNeural")])
    synth_calls: list[tuple[str, str, float]] = []

    class _FakeTTS:
        def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
            synth_calls.append((text, voice, speed))
            output_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return 1.1

    monkeypatch.setattr("src.web.api.build_tts_provider", lambda provider, language="en": _FakeTTS())

    with client:
        # Probar otra voz y otra velocidad distinta a la guardada en YAML (sin guardar YAML)
        r1 = client.post(
            "/api/tts/preview",
            json={
                "provider": "kokoro",
                "voice": "bm_lewis",
                "language": "en",
                "speed": 0.85,
            },
        )
        assert r1.status_code == 200, r1.text
        assert r1.json()["cached"] is False
        assert len(synth_calls) == 1
        assert synth_calls[0][1] == "bm_lewis"
        assert synth_calls[0][2] == pytest.approx(0.85)

        # Cambiar solo speed debe generar un preview distinto (no reusar caché de 0.85)
        r2 = client.post(
            "/api/tts/preview",
            json={
                "provider": "kokoro",
                "voice": "bm_lewis",
                "language": "en",
                "speed": 1.15,
            },
        )
        assert r2.status_code == 200, r2.text
        assert r2.json()["cached"] is False
        assert r2.json()["url"] != r1.json()["url"]
        assert len(synth_calls) == 2
        assert synth_calls[1][2] == pytest.approx(1.15)

        # El YAML del canal sigue intacto (no hizo falta guardarlo)
        saved_cfg, _ = load_channel_config("mystery_pool", channels_dir=tmp_path / "channels")
        assert saved_cfg.tts.provider == "edge"
        assert saved_cfg.tts.voice == "en-US-ChristopherNeural"
