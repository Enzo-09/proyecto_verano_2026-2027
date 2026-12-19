"""Subida segura de videos y miniaturas a YouTube Data API v3.

REGLA DE SEGURIDAD DURA:
`privacyStatus` está hardcodeado a `"private"`. Este módulo nunca acepta ni
permite `"public"` ni `"unlisted"` desde el código automatizado.

Soporta credenciales OAuth independientes por canal:
- `credentials/{channel_id}_client_secret.json`
- `credentials/{channel_id}_token.json`
"""

from __future__ import annotations

from dataclasses import dataclass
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
from src.models import (
    MetadataDocument,
    ScriptDocument,
    load_json_model,
    save_json_model,
)
from src.utils import console, get_logger

YOUTUBE_UPLOAD_SCOPES: Final[list[str]] = ["https://www.googleapis.com/auth/youtube.upload"]
FORCED_PRIVACY_STATUS: Final[Literal["private"]] = "private"

YOUTUBE_UPLOAD_QUOTA_UNITS: Final[int] = 1600
YOUTUBE_THUMBNAIL_QUOTA_UNITS: Final[int] = 50
YOUTUBE_DEFAULT_UPLOAD_QUOTA_UNITS: Final[int] = YOUTUBE_UPLOAD_QUOTA_UNITS + YOUTUBE_THUMBNAIL_QUOTA_UNITS
YOUTUBE_DAILY_QUOTA_LIMIT: Final[int] = 10_000
YOUTUBE_DAILY_VIDEOS_ESTIMATE: Final[int] = YOUTUBE_DAILY_QUOTA_LIMIT // YOUTUBE_DEFAULT_UPLOAD_QUOTA_UNITS

DEFAULT_CREDENTIALS_DIR = Path("credentials")
DEFAULT_CATEGORY_ID = "24"  # Entertainment
DEFAULT_CHUNK_SIZE_BYTES = 8 * 1024 * 1024  # 8 MB
DEFAULT_OAUTH_FLOW_TIMEOUT_SEC: Final[float] = 120.0

SCRIPT_FILENAME = "02_script.json"
FINAL_VIDEO_FILENAME = "05_final.mp4"
METADATA_FILENAME = "06_metadata.json"
THUMBNAIL_FILENAME = "06_thumbnail.png"

MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 5000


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
    """Lee `{channel_id}_client_secret.json` y devuelve un hash corto no sensible del proyecto GCP.

    Prioriza `client_id` (con fallback a `project_id`) para identificar si dos o más canales
    comparten la misma cuota diaria de YouTube Data API v3 sin exponer secretos.
    """
    client_secret_path, _ = get_channel_credential_paths(channel_id, credentials_dir)
    if not client_secret_path.is_file():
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
    a los 7 días en proyectos GCP en modo Testing).
    """
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    client_secret_path, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    has_client_secret = client_secret_path.is_file()
    has_token = token_path.is_file()
    gcp_project_key = get_gcp_project_key(channel_id, credentials_dir=credentials_dir) if has_client_secret else None

    if not has_client_secret:
        return {
            "has_client_secret": False,
            "has_token": has_token,
            "status": "missing_secret",
            "gcp_project_key": None,
            "error": None,
        }

    if not has_token:
        return {
            "has_client_secret": True,
            "has_token": False,
            "status": "missing_token",
            "gcp_project_key": gcp_project_key,
            "error": None,
        }

    try:
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPES)
    except Exception as exc:
        return {
            "has_client_secret": True,
            "has_token": True,
            "status": "expired",
            "gcp_project_key": gcp_project_key,
            "error": f"Token inválido o corrupto: {exc}",
        }

    if creds.valid:
        return {
            "has_client_secret": True,
            "has_token": True,
            "status": "connected",
            "gcp_project_key": gcp_project_key,
            "error": None,
        }

    if creds.expired and creds.refresh_token:
        if not validate_remote:
            return {
                "has_client_secret": True,
                "has_token": True,
                "status": "expired",
                "gcp_project_key": gcp_project_key,
                "error": "Token expirado.",
            }
        try:
            creds.refresh(Request())
            _atomic_write_text(creds.to_json(), token_path)
            return {
                "has_client_secret": True,
                "has_token": True,
                "status": "connected",
                "gcp_project_key": gcp_project_key,
                "error": None,
            }
        except Exception as exc:
            return {
                "has_client_secret": True,
                "has_token": True,
                "status": "expired",
                "gcp_project_key": gcp_project_key,
                "error": f"No se pudo refrescar el token OAuth: {exc}",
            }

    return {
        "has_client_secret": True,
        "has_token": True,
        "status": "expired",
        "gcp_project_key": gcp_project_key,
        "error": "El token OAuth venció y no posee refresh_token válido.",
    }


def run_channel_oauth_flow(
    channel_id: str,
    *,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
    timeout_sec: float = DEFAULT_OAUTH_FLOW_TIMEOUT_SEC,
) -> Path:
    """Ejecuta el flujo OAuth local para un canal con timeout y guarda `{channel_id}_token.json`."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    client_secret_path, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    if not client_secret_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo OAuth del canal `{channel_id}` en `{client_secret_path}`. "
            "Descargá tus credenciales OAuth 2.0 de Google Cloud Console y guardalas ahí "
            "(la carpeta `credentials/` está gitignoreada)."
        )

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), YOUTUBE_UPLOAD_SCOPES)
    creds = flow.run_local_server(port=0, timeout_seconds=timeout_sec)
    if creds is None:
        raise TimeoutError(
            f"El flujo OAuth para `{channel_id}` expiró tras {int(timeout_sec)}s sin completarse."
        )
    _atomic_write_text(creds.to_json(), token_path)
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

    lang = language.strip() or "en"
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
    """Autentica con OAuth 2.0 usando las credenciales exclusivas del canal."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    client_secret_path, token_path = get_channel_credential_paths(channel_id, credentials_dir)
    creds: Any = None

    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not client_secret_path.is_file():
                raise FileNotFoundError(
                    f"No se encontró el archivo OAuth del canal `{channel_id}` en `{client_secret_path}`. "
                    "Descargá tus credenciales OAuth 2.0 de Google Cloud Console y guardalas ahí "
                    "(la carpeta `credentials/` está gitignoreada)."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), YOUTUBE_UPLOAD_SCOPES)
            creds = flow.run_local_server(port=0)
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
    language = "en"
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
