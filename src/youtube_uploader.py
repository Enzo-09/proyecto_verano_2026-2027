"""Subida segura de videos y miniaturas a YouTube Data API v3.

REGLA DE SEGURIDAD DURA:
`privacyStatus` está hardcodeado a `"private"`. Este módulo nunca acepta ni
permite `"public"` ni `"unlisted"` desde el código automatizado.

Soporta credenciales OAuth independientes por canal (Brand Accounts bajo la misma
cuenta de Google o proyectos GCP separados):
- `credentials/{channel_id}_client_secret.json` (override opcional por canal)
  o `credentials/client_secret.json` (compartido por todos los canales)
- `credentials/{channel_id}_token.json` (token OAuth aislado por canal)
- `credentials/{channel_id}_connection.json` (identidad del canal YouTube vinculado)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Final, Literal

from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from src.db import get_job, init_db, record_upload_log, update_job_stage
from src.i18n import normalize_bcp47_language
from src.models import (
    MetadataDocument,
    ScriptDocument,
    load_json_model,
    save_json_model,
)
from src.utils import console, get_logger

YOUTUBE_UPLOAD_SCOPES: Final[list[str]] = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]
FORCED_PRIVACY_STATUS: Final[Literal["private"]] = "private"

YOUTUBE_UPLOAD_QUOTA_UNITS: Final[int] = 1600
YOUTUBE_THUMBNAIL_QUOTA_UNITS: Final[int] = 50
YOUTUBE_DEFAULT_UPLOAD_QUOTA_UNITS: Final[int] = YOUTUBE_UPLOAD_QUOTA_UNITS + YOUTUBE_THUMBNAIL_QUOTA_UNITS
YOUTUBE_DAILY_QUOTA_LIMIT: Final[int] = 10_000
YOUTUBE_DAILY_VIDEOS_ESTIMATE: Final[int] = YOUTUBE_DAILY_QUOTA_LIMIT // YOUTUBE_DEFAULT_UPLOAD_QUOTA_UNITS

DEFAULT_CREDENTIALS_DIR = Path("credentials")
SHARED_CLIENT_SECRET_FILENAME: Final[str] = "client_secret.json"
DEFAULT_OAUTH_REDIRECT_URI: Final[str] = "http://127.0.0.1:8000/api/auth/youtube/callback"
DEFAULT_CATEGORY_ID = "24"  # Entertainment
DEFAULT_CHUNK_SIZE_BYTES = 8 * 1024 * 1024  # 8 MB
DEFAULT_OAUTH_FLOW_TIMEOUT_SEC: Final[float] = 300.0

OAUTH_AUTHORIZATION_PARAMS: Final[dict[str, str]] = {
    "access_type": "offline",
    "include_granted_scopes": "true",
    "prompt": "select_account consent",
}

SCRIPT_FILENAME = "02_script.json"
FINAL_VIDEO_FILENAME = "05_final.mp4"
METADATA_FILENAME = "06_metadata.json"
THUMBNAIL_FILENAME = "06_thumbnail.png"

MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 5000


class DuplicateYouTubeChannelError(ValueError):
    """Error lanzado cuando una Cuenta de Marca ya está conectada a otro slot del laboratorio."""

    def __init__(
        self,
        message: str,
        *,
        youtube_channel_id: str,
        youtube_channel_title: str | None = None,
        existing_channel_id: str,
    ) -> None:
        super().__init__(message)
        self.youtube_channel_id = youtube_channel_id
        self.youtube_channel_title = youtube_channel_title
        self.existing_channel_id = existing_channel_id


@dataclass(slots=True)
class UploadResult:
    """Resultado de subir (o simular con `--dry-run`) un video a YouTube."""

    job_id: str
    channel_id: str
    video_id: str | None
    title: str
    privacy_status: Literal["private"]
    video_path: Path
    thumbnail_path: Path | None
    thumbnail_uploaded: bool
    dry_run: bool
    payload: dict[str, Any]


def get_oauth_redirect_uri() -> str:
    """Devuelve la Redirect URI canónica del backend para el callback OAuth de YouTube."""
    return os.getenv("YOUTUBE_OAUTH_REDIRECT_URI", "").strip() or DEFAULT_OAUTH_REDIRECT_URI


def get_channel_credential_paths(
    channel_id: str,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> tuple[Path, Path]:
    """Devuelve `(client_secret_path, token_path)` para un canal dado."""
    cleaned = channel_id.strip()
    if not cleaned:
        raise ValueError("`channel_id` no puede estar vacío.")
    root = Path(credentials_dir)
    return root / f"{cleaned}_client_secret.json", root / f"{cleaned}_token.json"


def resolve_client_secret_path(
    channel_id: str,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> Path | None:
    """Resuelve el archivo `client_secret.json` aplicable al canal.

    Prioriza `credentials/{channel_id}_client_secret.json` (override por canal) y hace
    fallback a `credentials/client_secret.json` (compartido entre todos los canales).
    """
    per_channel_secret, _ = get_channel_credential_paths(channel_id, credentials_dir)
    if per_channel_secret.is_file():
        return per_channel_secret
    shared_secret = Path(credentials_dir) / SHARED_CLIENT_SECRET_FILENAME
    if shared_secret.is_file():
        return shared_secret
    return None


def get_channel_connection_meta_path(
    channel_id: str,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> Path:
    """Devuelve la ruta `credentials/{channel_id}_connection.json` para metadata del canal vinculado."""
    cleaned = channel_id.strip()
    if not cleaned:
        raise ValueError("`channel_id` no puede estar vacío.")
    return Path(credentials_dir) / f"{cleaned}_connection.json"


def normalize_youtube_handle(handle: str | None) -> str | None:
    """Normaliza un `@handle` de YouTube (asegurando prefijo `@` si no está vacío)."""
    if handle is None:
        return None
    cleaned = handle.strip()
    if not cleaned:
        return None
    return cleaned if cleaned.startswith("@") else f"@{cleaned}"


def check_expected_handle_mismatch(
    connected_handle: str | None,
    expected_handle: str | None,
) -> tuple[bool, str | None]:
    """Compara el `@handle` conectado con `expected_youtube_handle` (case-insensitive)."""
    norm_expected = normalize_youtube_handle(expected_handle)
    norm_connected = normalize_youtube_handle(connected_handle)
    if not norm_expected or not norm_connected:
        return False, None
    if norm_connected.lower() != norm_expected.lower():
        return (
            True,
            f"El canal conectado ({norm_connected}) no coincide con el handle esperado ({norm_expected}).",
        )
    return False, None


def load_channel_connection_meta(
    channel_id: str,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> dict[str, Any] | None:
    """Lee `credentials/{channel_id}_connection.json` si existe y es válido."""
    meta_path = get_channel_connection_meta_path(channel_id, credentials_dir)
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def save_channel_connection_meta(
    channel_id: str,
    *,
    youtube_channel_id: str,
    youtube_channel_title: str | None,
    youtube_custom_url: str | None,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> Path:
    """Persiste atómicamente la identidad real del canal de YouTube vinculado."""
    meta_path = get_channel_connection_meta_path(channel_id, credentials_dir)
    payload = {
        "channel_id": channel_id.strip(),
        "youtube_channel_id": youtube_channel_id.strip(),
        "youtube_channel_title": (youtube_channel_title or "").strip() or None,
        "youtube_custom_url": normalize_youtube_handle(youtube_custom_url),
        "connected_at": datetime.now(timezone.utc).isoformat(),
    }
    return _atomic_write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", meta_path)


def find_duplicate_youtube_channel(
    youtube_channel_id: str,
    *,
    exclude_channel_id: str,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> tuple[str, dict[str, Any]] | None:
    """Busca si `youtube_channel_id` ya está vinculado activamente a otro `channel_id`."""
    target_yt_id = youtube_channel_id.strip()
    if not target_yt_id:
        return None
    root = Path(credentials_dir)
    if not root.is_dir():
        return None

    excluded = exclude_channel_id.strip()
    for meta_path in sorted(root.glob("*_connection.json")):
        other_channel_id = meta_path.name.removesuffix("_connection.json")
        if not other_channel_id or other_channel_id == excluded:
            continue
        _, other_token_path = get_channel_credential_paths(other_channel_id, root)
        if not other_token_path.is_file():
            continue
        meta = load_channel_connection_meta(other_channel_id, root)
        if not meta:
            continue
        existing_yt_id = str(meta.get("youtube_channel_id") or "").strip()
        if existing_yt_id and existing_yt_id == target_yt_id:
            return other_channel_id, meta
    return None


def fetch_youtube_channel_identity(creds: Any) -> dict[str, str | None]:
    """Consulta `youtube.channels().list(part='snippet', mine=True)` para identificar la Cuenta de Marca."""
    from googleapiclient.discovery import build

    service = build("youtube", "v3", credentials=creds)
    response = service.channels().list(part="snippet", mine=True).execute()
    items = response.get("items") if isinstance(response, dict) else None
    if not items or not isinstance(items, list):
        raise ValueError(
            "La cuenta de Google seleccionada no tiene ningún canal de YouTube asociado. "
            "Asegurate de seleccionar la Cuenta de Marca correcta en el selector de Google."
        )
    channel_item = items[0]
    yt_channel_id = str(channel_item.get("id") or "").strip()
    if not yt_channel_id:
        raise ValueError("La API de YouTube no devolvió `id` del canal autenticado.")
    snippet = channel_item.get("snippet") or {}
    yt_title = str(snippet.get("title") or "").strip() or None
    yt_custom_url = normalize_youtube_handle(snippet.get("customUrl"))
    return {
        "youtube_channel_id": yt_channel_id,
        "youtube_channel_title": yt_title,
        "youtube_custom_url": yt_custom_url,
    }


def disconnect_channel_oauth(
    channel_id: str,
    *,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> bool:
    """Desconecta un canal eliminando su token y metadata de conexión (mantiene `client_secret.json`)."""
    _, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    meta_path = get_channel_connection_meta_path(channel_id, credentials_dir)
    removed = False
    for path in (token_path, meta_path):
        if path.is_file():
            path.unlink(missing_ok=True)
            removed = True
    return removed


def _atomic_write_text(content: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def get_gcp_project_key(
    channel_id: str,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> str | None:
    """Lee el `client_secret.json` aplicable y devuelve un hash corto no sensible del proyecto GCP.

    Prioriza `client_id` (con fallback a `project_id`) para identificar si dos o más canales
    comparten la misma cuota diaria de YouTube Data API v3 sin exponer secretos.
    """
    client_secret_path = resolve_client_secret_path(channel_id, credentials_dir)
    if client_secret_path is None:
        return None
    try:
        raw = json.loads(client_secret_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None

    section = raw.get("installed") or raw.get("web") or raw
    if not isinstance(section, dict):
        return None

    identifier = str(section.get("client_id") or section.get("project_id") or "").strip()
    if not identifier:
        return None

    digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:12]
    return f"gcp_{digest}"


def inspect_channel_oauth_status(
    channel_id: str,
    *,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
    validate_remote: bool = True,
) -> dict[str, Any]:
    """Diagnostica el estado OAuth real de un canal (sin levantar flujo interactivo).

    Valida si el token existe y es válido o refrescable (detectando tokens vencidos
    a los 7 días en proyectos GCP en modo Testing) y adjunta la identidad del canal
    YouTube conectado si existe `credentials/{channel_id}_connection.json`.
    """
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    client_secret_path = resolve_client_secret_path(channel_id, credentials_dir)
    _, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    has_client_secret = client_secret_path is not None
    has_token = token_path.is_file()
    gcp_project_key = get_gcp_project_key(channel_id, credentials_dir=credentials_dir) if has_client_secret else None
    conn_meta = load_channel_connection_meta(channel_id, credentials_dir) if has_token else None

    identity_fields = {
        "youtube_channel_id": conn_meta.get("youtube_channel_id") if conn_meta else None,
        "youtube_channel_title": conn_meta.get("youtube_channel_title") if conn_meta else None,
        "youtube_custom_url": conn_meta.get("youtube_custom_url") if conn_meta else None,
        "connected_at": conn_meta.get("connected_at") if conn_meta else None,
    }

    if not has_client_secret:
        return {
            "has_client_secret": False,
            "has_token": has_token,
            "has_refresh_token": False,
            "status": "missing_secret",
            "gcp_project_key": None,
            "error": None,
            **identity_fields,
        }

    if not has_token:
        return {
            "has_client_secret": True,
            "has_token": False,
            "has_refresh_token": False,
            "status": "missing_token",
            "gcp_project_key": gcp_project_key,
            "error": None,
            **identity_fields,
        }

    try:
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPES)
    except Exception as exc:
        return {
            "has_client_secret": True,
            "has_token": True,
            "has_refresh_token": False,
            "status": "expired",
            "gcp_project_key": gcp_project_key,
            "error": f"Token inválido o corrupto: {exc}",
            **identity_fields,
        }

    has_refresh_token = bool(getattr(creds, "refresh_token", None))

    if creds.valid:
        return {
            "has_client_secret": True,
            "has_token": True,
            "has_refresh_token": has_refresh_token,
            "status": "connected",
            "gcp_project_key": gcp_project_key,
            "error": None,
            **identity_fields,
        }

    if creds.expired and creds.refresh_token:
        if not validate_remote:
            return {
                "has_client_secret": True,
                "has_token": True,
                "has_refresh_token": True,
                "status": "expired",
                "gcp_project_key": gcp_project_key,
                "error": "Token expirado.",
                **identity_fields,
            }
        try:
            creds.refresh(Request())
            _atomic_write_text(creds.to_json(), token_path)
            return {
                "has_client_secret": True,
                "has_token": True,
                "has_refresh_token": bool(getattr(creds, "refresh_token", None)),
                "status": "connected",
                "gcp_project_key": gcp_project_key,
                "error": None,
                **identity_fields,
            }
        except Exception as exc:
            return {
                "has_client_secret": True,
                "has_token": True,
                "has_refresh_token": has_refresh_token,
                "status": "expired",
                "gcp_project_key": gcp_project_key,
                "error": f"No se pudo refrescar el token OAuth: {exc}",
                **identity_fields,
            }

    return {
        "has_client_secret": True,
        "has_token": True,
        "has_refresh_token": has_refresh_token,
        "status": "expired",
        "gcp_project_key": gcp_project_key,
        "error": "El token OAuth venció y no posee refresh_token válido.",
        **identity_fields,
    }


def build_channel_oauth_authorization_url(
    channel_id: str,
    *,
    state: str,
    redirect_uri: str | None = None,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> tuple[str, str | None]:
    """Genera la URL de autorización OAuth de Google con selector de Cuenta de Marca y `refresh_token`."""
    from google_auth_oauthlib.flow import Flow

    client_secret_path = resolve_client_secret_path(channel_id, credentials_dir)
    if client_secret_path is None:
        per_channel_secret, _ = get_channel_credential_paths(channel_id, credentials_dir)
        shared_secret = Path(credentials_dir) / SHARED_CLIENT_SECRET_FILENAME
        raise FileNotFoundError(
            f"No se encontró `client_secret.json` para `{channel_id}` (buscado en `{per_channel_secret}` "
            f"y `{shared_secret}`). Descargá tus credenciales OAuth 2.0 de Google Cloud Console y guardalas ahí."
        )

    resolved_redirect = (redirect_uri or "").strip() or get_oauth_redirect_uri()
    flow = Flow.from_client_secrets_file(
        str(client_secret_path),
        scopes=YOUTUBE_UPLOAD_SCOPES,
        redirect_uri=resolved_redirect,
    )
    auth_url, _ = flow.authorization_url(
        state=state,
        **OAUTH_AUTHORIZATION_PARAMS,
    )
    code_verifier = getattr(flow, "code_verifier", None)
    return auth_url, code_verifier


def complete_channel_oauth_callback(
    channel_id: str,
    *,
    code: str,
    redirect_uri: str | None = None,
    code_verifier: str | None = None,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
    expected_youtube_handle: str | None = None,
    channel_display_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Intercambia el `code` OAuth, valida la Cuenta de Marca contra duplicados y persiste el token aislado."""
    from google_auth_oauthlib.flow import Flow

    client_secret_path = resolve_client_secret_path(channel_id, credentials_dir)
    _, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    if client_secret_path is None:
        raise FileNotFoundError(
            f"No se encontró `client_secret.json` para `{channel_id}` en `{credentials_dir}`."
        )

    resolved_redirect = (redirect_uri or "").strip() or get_oauth_redirect_uri()
    flow = Flow.from_client_secrets_file(
        str(client_secret_path),
        scopes=YOUTUBE_UPLOAD_SCOPES,
        redirect_uri=resolved_redirect,
    )
    if code_verifier:
        flow.code_verifier = code_verifier

    # Con `include_granted_scopes="true"`, Google puede devolver scopes adicionales ya otorgados.
    os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")
    flow.fetch_token(code=code)
    creds = flow.credentials

    if not getattr(creds, "refresh_token", None):
        raise RuntimeError(
            "Google no devolvió `refresh_token` para este canal. "
            "Asegurate de aceptar los permisos o revocá el acceso previo en "
            "https://myaccount.google.com/permissions y volvé a conectar."
        )

    identity = fetch_youtube_channel_identity(creds)
    yt_channel_id = str(identity["youtube_channel_id"])
    yt_title = identity.get("youtube_channel_title")
    yt_custom_url = identity.get("youtube_custom_url")

    duplicate = find_duplicate_youtube_channel(
        yt_channel_id,
        exclude_channel_id=channel_id,
        credentials_dir=credentials_dir,
    )
    if duplicate is not None:
        other_channel_id, other_meta = duplicate
        other_name = (channel_display_names or {}).get(other_channel_id) or other_channel_id
        yt_label = yt_title or yt_custom_url or yt_channel_id
        if yt_custom_url and yt_title:
            yt_label = f"{yt_title} ({yt_custom_url})"
        raise DuplicateYouTubeChannelError(
            f"Esta Cuenta de Marca ({yt_label}) ya está conectada al canal {other_name} (`{other_channel_id}`). "
            "Desconectala primero o elegí otra Cuenta de Marca en el selector de Google.",
            youtube_channel_id=yt_channel_id,
            youtube_channel_title=yt_title or other_meta.get("youtube_channel_title"),
            existing_channel_id=other_channel_id,
        )

    _atomic_write_text(creds.to_json(), token_path)
    save_channel_connection_meta(
        channel_id,
        youtube_channel_id=yt_channel_id,
        youtube_channel_title=yt_title,
        youtube_custom_url=yt_custom_url,
        credentials_dir=credentials_dir,
    )

    handle_mismatch, handle_warning = check_expected_handle_mismatch(
        yt_custom_url,
        expected_youtube_handle,
    )
    return {
        "channel_id": channel_id,
        "token_path": str(token_path),
        "youtube_channel_id": yt_channel_id,
        "youtube_channel_title": yt_title,
        "youtube_custom_url": yt_custom_url,
        "expected_youtube_handle": normalize_youtube_handle(expected_youtube_handle),
        "handle_mismatch": handle_mismatch,
        "handle_warning": handle_warning,
    }


def run_channel_oauth_flow(
    channel_id: str,
    *,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
    timeout_sec: float = DEFAULT_OAUTH_FLOW_TIMEOUT_SEC,
) -> Path:
    """Ejecuta el flujo OAuth local (CLI) con selector de Cuenta de Marca y guarda `{channel_id}_token.json`."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    client_secret_path = resolve_client_secret_path(channel_id, credentials_dir)
    _, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    if client_secret_path is None:
        per_channel_secret, _ = get_channel_credential_paths(channel_id, credentials_dir)
        raise FileNotFoundError(
            f"No se encontró el archivo OAuth del canal `{channel_id}` en `{per_channel_secret}` "
            f"ni `{Path(credentials_dir) / SHARED_CLIENT_SECRET_FILENAME}`. "
            "Descargá tus credenciales OAuth 2.0 de Google Cloud Console y guardalas ahí "
            "(la carpeta `credentials/` está gitignoreada)."
        )

    os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")
    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), YOUTUBE_UPLOAD_SCOPES)
    creds = flow.run_local_server(
        port=0,
        timeout_seconds=timeout_sec,
        **OAUTH_AUTHORIZATION_PARAMS,
    )
    if creds is None:
        raise TimeoutError(
            f"El flujo OAuth para `{channel_id}` expiró tras {int(timeout_sec)}s sin completarse."
        )

    identity = fetch_youtube_channel_identity(creds)
    yt_channel_id = str(identity["youtube_channel_id"])
    duplicate = find_duplicate_youtube_channel(
        yt_channel_id,
        exclude_channel_id=channel_id,
        credentials_dir=credentials_dir,
    )
    if duplicate is not None:
        other_channel_id, _ = duplicate
        raise DuplicateYouTubeChannelError(
            f"Esta Cuenta de Marca ya está conectada al canal `{other_channel_id}`.",
            youtube_channel_id=yt_channel_id,
            youtube_channel_title=identity.get("youtube_channel_title"),
            existing_channel_id=other_channel_id,
        )

    _atomic_write_text(creds.to_json(), token_path)
    save_channel_connection_meta(
        channel_id,
        youtube_channel_id=yt_channel_id,
        youtube_channel_title=identity.get("youtube_channel_title"),
        youtube_custom_url=identity.get("youtube_custom_url"),
        credentials_dir=credentials_dir,
    )
    return token_path


def build_upload_payload(
    metadata: MetadataDocument,
    *,
    title_index: int = 0,
    language: str = "en",
    category_id: str = DEFAULT_CATEGORY_ID,
) -> dict[str, Any]:
    """Construye y valida el body de `videos.insert` con `privacyStatus='private'` fijo."""
    if not (0 <= title_index < len(metadata.title_options)):
        raise ValueError(
            f"`title_index` fuera de rango: {title_index} "
            f"(debe estar entre 0 y {len(metadata.title_options) - 1})."
        )

    title = metadata.title_options[title_index].strip()
    if not title:
        raise ValueError("El título seleccionado está vacío.")
    if len(title) > MAX_TITLE_CHARS:
        raise ValueError(
            f"El título seleccionado excede el límite de YouTube ({len(title)}/{MAX_TITLE_CHARS} caracteres)."
        )

    description = metadata.description.strip()
    if not description:
        raise ValueError("La descripción no puede estar vacía.")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise ValueError(
            f"La descripción excede el límite de YouTube ({len(description)}/{MAX_DESCRIPTION_CHARS} caracteres)."
        )

    lang = normalize_bcp47_language(language)
    payload: dict[str, Any] = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": [tag.strip() for tag in metadata.tags if tag.strip()],
            "categoryId": str(category_id),
            "defaultLanguage": lang,
            "defaultAudioLanguage": lang,
        },
        "status": {
            "privacyStatus": FORCED_PRIVACY_STATUS,
            "selfDeclaredMadeForKids": False,
        },
    }
    assert payload["status"]["privacyStatus"] == "private"
    return payload


def authenticate_youtube(
    channel_id: str,
    *,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> Any:
    """Autentica con OAuth 2.0 usando el token aislado del canal y refresca automáticamente si expiró."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    logger = get_logger(__name__)
    client_secret_path = resolve_client_secret_path(channel_id, credentials_dir)
    per_channel_secret, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    creds: Any = None

    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            logger.info("Refrescando token OAuth expirado para canal=%s...", channel_id)
            creds.refresh(Request())
        else:
            if client_secret_path is None:
                raise FileNotFoundError(
                    f"No se encontró `client_secret.json` para el canal `{channel_id}` "
                    f"(buscado en `{per_channel_secret}` y `{Path(credentials_dir) / SHARED_CLIENT_SECRET_FILENAME}`). "
                    "Descargá tus credenciales OAuth 2.0 de Google Cloud Console y guardalas ahí "
                    "(la carpeta `credentials/` está gitignoreada)."
                )
            os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), YOUTUBE_UPLOAD_SCOPES)
            creds = flow.run_local_server(port=0, **OAUTH_AUTHORIZATION_PARAMS)
        _atomic_write_text(creds.to_json(), token_path)

    return build("youtube", "v3", credentials=creds)


def _resolve_thumbnail_path(run_dir: Path, metadata: MetadataDocument) -> Path | None:
    candidates = [
        Path(metadata.thumbnail_path),
        run_dir / THUMBNAIL_FILENAME,
        run_dir / "06_thumbnail.jpg",
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _thumbnail_mimetype(path: Path) -> str:
    return "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"


def upload_video(
    job_id: str,
    *,
    title_index: int = 0,
    dry_run: bool = False,
    channel_id: str | None = None,
    runs_dir: str | Path = "runs",
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
    db_path: str | Path | None = None,
    youtube_service: Any | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE_BYTES,
    show_progress: bool = True,
) -> UploadResult:
    """Sube `05_final.mp4` y `06_thumbnail.png` a YouTube siempre en estado `private`."""
    logger = get_logger(__name__)
    run_dir = Path(runs_dir) / job_id

    metadata_path = run_dir / METADATA_FILENAME
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadatos no encontrados: {metadata_path}. Ejecutá primero `package`.")
    metadata = load_json_model(MetadataDocument, metadata_path)

    video_path = run_dir / FINAL_VIDEO_FILENAME
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise FileNotFoundError(f"Video final no encontrado o vacío: {video_path}. Ejecutá primero `video`.")

    resolved_channel_id = (channel_id or "").strip()
    language: str | None = None
    script_path = run_dir / SCRIPT_FILENAME
    if script_path.is_file():
        script = load_json_model(ScriptDocument, script_path)
        if not resolved_channel_id:
            resolved_channel_id = script.channel_id
        language = script.language
    if not resolved_channel_id:
        raise ValueError(
            f"No se pudo determinar `channel_id` para el job `{job_id}`. Pasalo explícitamente o verificá `02_script.json`."
        )
    if not language:
        try:
            from src.utils import load_effective_channel_config

            eff_cfg, _ = load_effective_channel_config(run_dir, resolved_channel_id)
            language = eff_cfg.language
        except Exception:
            language = "en"

    thumbnail_path = _resolve_thumbnail_path(run_dir, metadata)
    payload = build_upload_payload(metadata, title_index=title_index, language=language)
    if payload["status"]["privacyStatus"] != FORCED_PRIVACY_STATUS:
        raise RuntimeError("Violación de seguridad: `privacyStatus` debe ser estrictamente 'private'.")

    selected_title = payload["snippet"]["title"]

    if dry_run:
        logger.info(
            "[DRY-RUN] Payload validado para job=%s (canal=%s, privacy=%s, titulo=%r, miniatura=%s).",
            job_id,
            resolved_channel_id,
            FORCED_PRIVACY_STATUS,
            selected_title,
            thumbnail_path or "ninguna",
        )
        return UploadResult(
            job_id=job_id,
            channel_id=resolved_channel_id,
            video_id=None,
            title=selected_title,
            privacy_status=FORCED_PRIVACY_STATUS,
            video_path=video_path,
            thumbnail_path=thumbnail_path,
            thumbnail_uploaded=False,
            dry_run=True,
            payload=payload,
        )

    from googleapiclient.http import MediaFileUpload

    service = youtube_service or authenticate_youtube(resolved_channel_id, credentials_dir=credentials_dir)
    total_bytes = video_path.stat().st_size
    media = MediaFileUpload(
        str(video_path),
        chunksize=chunk_size,
        resumable=True,
        mimetype="video/mp4",
    )
    request = service.videos().insert(
        part="snippet,status",
        body=payload,
        media_body=media,
    )

    response: dict[str, Any] | None = None
    if show_progress:
        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("{task.percentage:>5.1f}%"),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task(f"Subiendo {video_path.name}", total=total_bytes)
            while response is None:
                status, response = request.next_chunk()
                if status is not None:
                    progress.update(task_id, completed=int(status.progress() * total_bytes))
            progress.update(task_id, completed=total_bytes)
    else:
        while response is None:
            _, response = request.next_chunk()

    video_id = str(response.get("id") or "").strip()
    if not video_id:
        raise RuntimeError(f"La API de YouTube no devolvió `id` de video: {response}")

    thumbnail_uploaded = False
    if thumbnail_path is not None:
        logger.info("Subiendo miniatura %s para video_id=%s...", thumbnail_path, video_id)
        thumb_media = MediaFileUpload(str(thumbnail_path), mimetype=_thumbnail_mimetype(thumbnail_path))
        service.thumbnails().set(videoId=video_id, media_body=thumb_media).execute()
        thumbnail_uploaded = True

    updated_metadata = metadata.model_copy(
        update={
            "selected_title_index": title_index,
            "youtube_video_id": video_id,
        }
    )
    save_json_model(updated_metadata, metadata_path)

    init_db(db_path)
    if get_job(job_id, db_path=db_path) is not None:
        update_job_stage(
            job_id,
            status="uploaded",
            current_stage="upload",
            clear_error=True,
            db_path=db_path,
        )

    quota_units = YOUTUBE_UPLOAD_QUOTA_UNITS + (
        YOUTUBE_THUMBNAIL_QUOTA_UNITS if thumbnail_uploaded else 0
    )
    gcp_project_key = (
        get_gcp_project_key(resolved_channel_id, credentials_dir=credentials_dir)
        or f"channel:{resolved_channel_id}"
    )
    record_upload_log(
        job_id,
        resolved_channel_id,
        gcp_project_key,
        youtube_video_id=video_id,
        quota_units=quota_units,
        db_path=db_path,
    )

    logger.info(
        "Video subido como PRIVADO: job=%s, video_id=%s, miniatura=%s",
        job_id,
        video_id,
        thumbnail_uploaded,
    )
    return UploadResult(
        job_id=job_id,
        channel_id=resolved_channel_id,
        video_id=video_id,
        title=selected_title,
        privacy_status=FORCED_PRIVACY_STATUS,
        video_path=video_path,
        thumbnail_path=thumbnail_path,
        thumbnail_uploaded=thumbnail_uploaded,
        dry_run=False,
        payload=payload,
    )
