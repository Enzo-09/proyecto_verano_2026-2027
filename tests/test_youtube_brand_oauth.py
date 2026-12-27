"""Tests para blindaje OAuth multi-canal con Cuentas de Marca (Brand Accounts) de YouTube."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import yaml
from fastapi.testclient import TestClient

from src.utils import load_channel_config
from src.web.api import create_app
from src.youtube_uploader import (
    DEFAULT_OAUTH_REDIRECT_URI,
    YOUTUBE_UPLOAD_SCOPES,
    authenticate_youtube,
    get_channel_connection_meta_path,
    get_channel_credential_paths,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

BRAND_CHANNELS = {
    "scifi_hfy_en": ("Bedtime History", "@Bedtime-History01", "UC_BEDTIME_01"),
    "horror_nosleep_en": ("Uncharted Archive", "@UnchartedArchive09", "UC_UNCHARTED_09"),
    "relatos_nocturnos_es": ("Relatos Nocturnos", "@relatos-nocturnos01", "UC_RELATOS_01"),
    "confesiones_venganza_es": (
        "Confesiones de Venganza",
        "@Confesiones-de-Venganza-Reddit",
        "UC_VENGANZA_01",
    ),
}


def _write_channel_yaml(
    channels_dir: Path,
    slug: str,
    name: str,
    expected_handle: str | None = None,
) -> None:
    channels_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "channel_id": slug,
        "name": name,
        "expected_youtube_handle": expected_handle,
        "language": "es" if slug.endswith("_es") else "en",
        "niche": "storytelling",
        "source": {"type": "original", "subreddits": []},
        "llm": {"provider": "openai", "model": "gpt-4o-mini"},
        "tts": {"provider": "edge", "voice": "en-US-GuyNeural"},
        "audio": {"ambient_db": -24.0, "target_lufs": -16.0},
        "visual": {
            "mode": "scenes",
            "resolution": "1920x1080",
            "fps": 30,
            "enable_subtitles": True,
            "image_provider": "mock",
        },
        "packaging": {
            "thumbnail_template": "horror_high_contrast",
            "brand_colors": ["#F59E0B"],
            "default_tags": ["story"],
        },
    }
    (channels_dir / f"{slug}.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False),
        encoding="utf-8",
    )


def _write_shared_client_secret(credentials_dir: Path) -> Path:
    credentials_dir.mkdir(parents=True, exist_ok=True)
    path = credentials_dir / "client_secret.json"
    payload = {
        "installed": {
            "client_id": "shared-brand-client.apps.googleusercontent.com",
            "project_id": "yt-story-lab",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_secret": "SHARED_CLIENT_SECRET_MOCK",
            "redirect_uris": ["http://localhost"],
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_fake_creds(channel_id: str, *, refresh_token: str | None = None) -> MagicMock:
    rt = refresh_token if refresh_token is not None else f"1//refresh_{channel_id}"
    creds = MagicMock()
    creds.valid = True
    creds.expired = False
    creds.refresh_token = rt
    creds.to_json.return_value = json.dumps(
        {
            "token": f"ya29.access_{channel_id}",
            "refresh_token": rt,
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "shared-brand-client.apps.googleusercontent.com",
            "client_secret": "SHARED_CLIENT_SECRET_MOCK",
            "scopes": YOUTUBE_UPLOAD_SCOPES,
        }
    )
    return creds


def test_real_channel_yamls_define_expected_youtube_handles() -> None:
    """Los 4 YAMLs reales del proyecto definen `expected_youtube_handle` válido."""
    channels_dir = REPO_ROOT / "channels"
    for slug, (_title, expected_handle, _yt_id) in BRAND_CHANNELS.items():
        cfg, _ = load_channel_config(channels_dir / f"{slug}.yaml", channels_dir=channels_dir)
        assert cfg.channel_id == slug
        assert cfg.expected_youtube_handle == expected_handle


def test_brand_account_oauth_url_state_isolation_duplicates_and_disconnect(tmp_path: Path) -> None:
    """Verifica aislamiento de tokens, parámetros Brand Account, anti-duplicados, warning y desconexión."""
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    creds_dir = tmp_path / "credentials"
    db_path = tmp_path / "test.db"

    _write_shared_client_secret(creds_dir)
    for slug, (title, handle, _yt_id) in BRAND_CHANNELS.items():
        _write_channel_yaml(channels_dir, slug, title, expected_handle=handle)

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        credentials_dir=creds_dir,
        db_path=db_path,
        web_dist_dir=tmp_path / "missing_dist",
    )

    with TestClient(app) as client:
        # 1. Iniciar flujo OAuth para `relatos_nocturnos_es` usando solo `client_secret.json` compartido
        start_resp = client.post("/api/channels/relatos_nocturnos_es/auth/start")
        assert start_resp.status_code == 202, start_resp.text
        start_data = start_resp.json()
        assert start_data["redirect_uri"] == DEFAULT_OAUTH_REDIRECT_URI

        parsed = urlparse(start_data["auth_url"])
        qs = parse_qs(parsed.query)
        assert qs["access_type"] == ["offline"]
        assert qs["include_granted_scopes"] == ["true"]
        assert qs["prompt"] == ["select_account consent"]
        assert qs["redirect_uri"] == [DEFAULT_OAUTH_REDIRECT_URI]
        state_relatos = qs["state"][0]
        assert state_relatos.startswith("relatos_nocturnos_es:")

        # 2. Completar callback OAuth para `relatos_nocturnos_es`
        fake_creds_relatos = _make_fake_creds("relatos_nocturnos_es")
        fake_flow = MagicMock()
        fake_flow.credentials = fake_creds_relatos

        with (
            patch("google_auth_oauthlib.flow.Flow.from_client_secrets_file", return_value=fake_flow),
            patch(
                "src.youtube_uploader.fetch_youtube_channel_identity",
                return_value={
                    "youtube_channel_id": "UC_RELATOS_01",
                    "youtube_channel_title": "Relatos Nocturnos",
                    "youtube_custom_url": "@relatos-nocturnos01",
                },
            ),
        ):
            cb_resp = client.get(
                "/api/auth/youtube/callback",
                params={"state": state_relatos, "code": "fake_auth_code_1"},
            )
        assert cb_resp.status_code == 200
        assert "Relatos Nocturnos" in cb_resp.text
        assert "@relatos-nocturnos01" in cb_resp.text

        # Verificar que el token y la metadata se escribieron solo en `relatos_nocturnos_es`
        _, tok_relatos = get_channel_credential_paths("relatos_nocturnos_es", creds_dir)
        meta_relatos = get_channel_connection_meta_path("relatos_nocturnos_es", creds_dir)
        assert tok_relatos.is_file()
        assert meta_relatos.is_file()
        meta_json = json.loads(meta_relatos.read_text(encoding="utf-8"))
        assert meta_json["youtube_channel_id"] == "UC_RELATOS_01"
        assert meta_json["youtube_channel_title"] == "Relatos Nocturnos"
        assert meta_json["youtube_custom_url"] == "@relatos-nocturnos01"

        # Reutilizar el mismo `state` debe ser rechazado (single-use)
        replay_resp = client.get(
            "/api/auth/youtube/callback",
            params={"state": state_relatos, "code": "fake_auth_code_1"},
        )
        assert replay_resp.status_code == 400

        # 3. Intentar vincular la MISMA Cuenta de Marca (`UC_RELATOS_01`) en `confesiones_venganza_es`
        start_venganza = client.post("/api/channels/confesiones_venganza_es/auth/start").json()
        state_venganza = parse_qs(urlparse(start_venganza["auth_url"]).query)["state"][0]

        fake_flow_dup = MagicMock()
        fake_flow_dup.credentials = _make_fake_creds("confesiones_venganza_es")
        with (
            patch("google_auth_oauthlib.flow.Flow.from_client_secrets_file", return_value=fake_flow_dup),
            patch(
                "src.youtube_uploader.fetch_youtube_channel_identity",
                return_value={
                    "youtube_channel_id": "UC_RELATOS_01",
                    "youtube_channel_title": "Relatos Nocturnos",
                    "youtube_custom_url": "@relatos-nocturnos01",
                },
            ),
        ):
            dup_resp = client.get(
                "/api/auth/youtube/callback",
                params={"state": state_venganza, "code": "fake_auth_code_dup"},
            )
        assert dup_resp.status_code == 409
        assert "ya está conectada al canal" in dup_resp.text
        assert "relatos_nocturnos_es" in dup_resp.text
        # No debe haber escrito token para `confesiones_venganza_es`
        _, tok_venganza = get_channel_credential_paths("confesiones_venganza_es", creds_dir)
        assert not tok_venganza.exists()

        # 4. Vincular `confesiones_venganza_es` con handle distinto al esperado -> advertencia clara
        start_venganza2 = client.post(
            "/api/channels/confesiones_venganza_es/auth/start", params={"force": "true"}
        ).json()
        state_venganza2 = parse_qs(urlparse(start_venganza2["auth_url"]).query)["state"][0]
        with (
            patch("google_auth_oauthlib.flow.Flow.from_client_secrets_file", return_value=fake_flow_dup),
            patch(
                "src.youtube_uploader.fetch_youtube_channel_identity",
                return_value={
                    "youtube_channel_id": "UC_OTRO_CANAL_99",
                    "youtube_channel_title": "Otro Canal",
                    "youtube_custom_url": "@otro-canal-distinto",
                },
            ),
        ):
            warn_resp = client.get(
                "/api/auth/youtube/callback",
                params={"state": state_venganza2, "code": "fake_auth_code_warn"},
            )
        assert warn_resp.status_code == 200
        assert "no coincide con el handle esperado" in warn_resp.text
        assert "@Confesiones-de-Venganza-Reddit" in warn_resp.text

        # Verificar `/api/channels/auth-status` con mocks de credenciales válidas
        def _fake_load_user_file(filename: str, scopes: list[str]):
            cred = MagicMock()
            cred.valid = True
            cred.expired = False
            cred.refresh_token = "1//valid_rt"
            return cred

        with patch(
            "google.oauth2.credentials.Credentials.from_authorized_user_file",
            side_effect=_fake_load_user_file,
        ):
            st = client.get("/api/channels/auth-status").json()
        assert st["redirect_uri"] == DEFAULT_OAUTH_REDIRECT_URI
        by_id = {c["channel_id"]: c for c in st["channels"]}
        assert by_id["relatos_nocturnos_es"]["status"] == "connected"
        assert by_id["relatos_nocturnos_es"]["youtube_channel_title"] == "Relatos Nocturnos"
        assert by_id["relatos_nocturnos_es"]["youtube_custom_url"] == "@relatos-nocturnos01"
        assert by_id["relatos_nocturnos_es"]["handle_mismatch"] is False

        assert by_id["confesiones_venganza_es"]["status"] == "connected"
        assert by_id["confesiones_venganza_es"]["handle_mismatch"] is True
        assert "@Confesiones-de-Venganza-Reddit" in (by_id["confesiones_venganza_es"]["handle_warning"] or "")

        # 5. Desconectar individualmente `confesiones_venganza_es` sin afectar a `relatos_nocturnos_es`
        disc = client.delete("/api/channels/confesiones_venganza_es/auth")
        assert disc.status_code == 200
        assert disc.json()["status"] == "disconnected"
        assert not tok_venganza.exists()
        assert not get_channel_connection_meta_path("confesiones_venganza_es", creds_dir).exists()
        assert tok_relatos.is_file()
        assert (creds_dir / "client_secret.json").is_file()


def test_automatic_refresh_token_isolated_across_all_4_channels(tmp_path: Path) -> None:
    """Verifica refresco automático de `refresh_token` aislado para cada uno de los 4 canales al subir."""
    creds_dir = tmp_path / "credentials"
    _write_shared_client_secret(creds_dir)

    # Sembrar 4 tokens expirados con refresh_token distinto para cada canal
    for slug in BRAND_CHANNELS:
        _, token_path = get_channel_credential_paths(slug, creds_dir)
        token_path.write_text(
            json.dumps(
                {
                    "token": f"ya29.expired_{slug}",
                    "refresh_token": f"1//rt_{slug}",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "client_id": "shared-brand-client.apps.googleusercontent.com",
                    "client_secret": "SHARED_CLIENT_SECRET_MOCK",
                    "scopes": YOUTUBE_UPLOAD_SCOPES,
                }
            ),
            encoding="utf-8",
        )

    refreshed_channels: list[str] = []

    def _fake_from_authorized_user_file(filename: str, scopes: list[str]):
        raw = json.loads(Path(filename).read_text(encoding="utf-8"))
        slug = Path(filename).name.removesuffix("_token.json")
        cred = MagicMock()
        cred.valid = False
        cred.expired = True
        cred.refresh_token = raw["refresh_token"]

        def _do_refresh(_request):
            refreshed_channels.append(slug)
            cred.valid = True
            cred.expired = False
            cred.to_json.return_value = json.dumps(
                {**raw, "token": f"ya29.refreshed_{slug}"}
            )

        cred.refresh.side_effect = _do_refresh
        cred.to_json.return_value = json.dumps(raw)
        return cred

    with (
        patch(
            "google.oauth2.credentials.Credentials.from_authorized_user_file",
            side_effect=_fake_from_authorized_user_file,
        ),
        patch("googleapiclient.discovery.build", return_value=MagicMock()) as mock_build,
    ):
        for slug in BRAND_CHANNELS:
            svc = authenticate_youtube(slug, credentials_dir=creds_dir)
            assert svc is not None

    assert refreshed_channels == list(BRAND_CHANNELS.keys())
    assert mock_build.call_count == 4

    # Verificar que cada archivo `{channel_id}_token.json` fue actualizado de forma independiente
    for slug in BRAND_CHANNELS:
        _, token_path = get_channel_credential_paths(slug, creds_dir)
        saved = json.loads(token_path.read_text(encoding="utf-8"))
        assert saved["token"] == f"ya29.refreshed_{slug}"
        assert saved["refresh_token"] == f"1//rt_{slug}"
