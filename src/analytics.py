"""Sincronización de métricas con YouTube Analytics API v2 y agregación de experimentos."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from src.db import init_db, list_jobs, list_video_metrics, upsert_video_metrics
from src.models import (
    AudioManifest,
    ChannelConfig,
    MetadataDocument,
    VideoManifest,
    load_json_model,
)
from src.utils import get_logger, load_channel_config
from src.youtube_uploader import (
    DEFAULT_CREDENTIALS_DIR,
    METADATA_FILENAME,
    get_channel_credential_paths,
)

YOUTUBE_ANALYTICS_SCOPES: Final[list[str]] = [
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
VIDEO_MANIFEST_FILENAME = "05_video_manifest.json"


@dataclass(slots=True)
class SyncedMetricRecord:
    """Resumen de una métrica sincronizada y persistida en SQLite."""

    youtube_video_id: str
    job_id: str
    channel_id: str
    views: int
    impressions: int
    ctr_pct: float
    retention_30s_pct: float
    avg_view_percentage: float
    avg_view_duration_sec: float
    mocked: bool


@dataclass(slots=True)
class SyncMetricsResult:
    """Resultado global de ejecutar `sync_metrics`."""

    synced: list[SyncedMetricRecord]
    errors: list[tuple[str, str]]
    mocked: bool


def get_channel_analytics_token_path(
    channel_id: str,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> Path:
    """Devuelve la ruta del token OAuth para YouTube Analytics de un canal."""
    cleaned = channel_id.strip()
    if not cleaned:
        raise ValueError("`channel_id` no puede estar vacío.")
    return Path(credentials_dir) / f"{cleaned}_analytics_token.json"


def authenticate_youtube_analytics(
    channel_id: str,
    *,
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
) -> Any:
    """Autentica con OAuth 2.0 por canal usando el scope `yt-analytics.readonly`."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    client_secret_path, _ = get_channel_credential_paths(channel_id, credentials_dir)
    token_path = get_channel_analytics_token_path(channel_id, credentials_dir)
    creds: Any = None

    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_ANALYTICS_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not client_secret_path.is_file():
                raise FileNotFoundError(
                    f"No se encontró el archivo OAuth del canal `{channel_id}` en `{client_secret_path}`. "
                    "Guardá las credenciales OAuth 2.0 del canal en `credentials/` o usá `--mock`."
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(client_secret_path), YOUTUBE_ANALYTICS_SCOPES
            )
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("youtubeAnalytics", "v2", credentials=creds)


def _try_load_model(model_cls: type[Any], path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return load_json_model(model_cls, path)
    except (ValidationError, OSError):
        return None


def _get_video_duration_sec(run_dir: Path) -> float | None:
    video_manifest = _try_load_model(VideoManifest, run_dir / VIDEO_MANIFEST_FILENAME)
    if video_manifest is not None:
        return float(video_manifest.duration_sec)
    audio_manifest = _try_load_model(AudioManifest, run_dir / AUDIO_MANIFEST_FILENAME)
    if audio_manifest is not None:
        return float(audio_manifest.duration_sec)
    return None


def generate_mock_metrics(
    *,
    channel_id: str,
    job_id: str,
    youtube_video_id: str,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """Genera métricas deterministas y realistas de prueba para canales nuevos (`--mock`)."""
    digest = hashlib.sha256(f"{channel_id}:{job_id}:{youtube_video_id}".encode("utf-8")).digest()

    def _unit(offset: int) -> float:
        raw = int.from_bytes(digest[offset : offset + 4], "big")
        return raw / float(0xFFFFFFFF)

    impressions = int(5_000 + _unit(0) * 95_000)
    ctr_pct = round(3.5 + _unit(4) * 7.0, 2)
    views = max(1, int(round(impressions * (ctr_pct / 100.0))))
    retention_30s_pct = round(48.0 + _unit(8) * 34.0, 2)
    avg_view_percentage = round(max(20.0, min(retention_30s_pct - 5.0, 30.0 + _unit(12) * 38.0)), 2)

    base_duration = duration_sec if duration_sec and duration_sec > 0 else 600.0
    avg_view_duration_sec = round(base_duration * (avg_view_percentage / 100.0), 1)

    return {
        "views": views,
        "impressions": impressions,
        "ctr_pct": ctr_pct,
        "retention_30s_pct": retention_30s_pct,
        "avg_view_percentage": avg_view_percentage,
        "avg_view_duration_sec": avg_view_duration_sec,
    }


def fetch_video_metrics_from_api(
    analytics_service: Any,
    youtube_video_id: str,
    *,
    duration_sec: float | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Consulta YouTube Analytics API v2 para un video y normaliza los campos clave."""
    today = date.today()
    resolved_end = end_date or today.isoformat()
    resolved_start = start_date or (today - timedelta(days=365)).isoformat()

    response = (
        analytics_service.reports()
        .query(
            ids="channel==MINE",
            startDate=resolved_start,
            endDate=resolved_end,
            metrics="views,averageViewDuration,averageViewPercentage",
            filters=f"video=={youtube_video_id}",
        )
        .execute()
    )

    headers = [col.get("name") for col in response.get("columnHeaders", [])]
    rows = response.get("rows") or []
    values: dict[str, float] = {}
    if rows:
        for name, val in zip(headers, rows[0]):
            if name:
                values[name] = float(val or 0.0)

    views = int(round(values.get("views", 0.0)))
    avg_view_duration_sec = round(values.get("averageViewDuration", 0.0), 2)
    avg_view_percentage = round(values.get("averageViewPercentage", 0.0), 2)
    impressions = int(round(values.get("impressions", 0.0)))
    ctr_pct = round(values.get("impressionClickThroughRate", 0.0), 2)

    # Retención a los 30s vía curva `audienceWatchRatio` (opcional si hay datos suficientes)
    retention_30s_pct = 0.0
    try:
        ret_resp = (
            analytics_service.reports()
            .query(
                ids="channel==MINE",
                startDate=resolved_start,
                endDate=resolved_end,
                metrics="audienceWatchRatio",
                dimensions="elapsedVideoTimeRatio",
                filters=f"video=={youtube_video_id};audienceType==ORGANIC",
            )
            .execute()
        )
        ret_rows = ret_resp.get("rows") or []
        if ret_rows:
            target_ratio = (30.0 / duration_sec) if (duration_sec and duration_sec > 0) else 0.05
            target_ratio = max(0.01, min(1.0, target_ratio))
            closest = min(ret_rows, key=lambda r: abs(float(r[0]) - target_ratio))
            retention_30s_pct = round(float(closest[1]) * 100.0, 2)
    except Exception:
        retention_30s_pct = 0.0

    return {
        "views": views,
        "impressions": impressions,
        "ctr_pct": ctr_pct,
        "retention_30s_pct": retention_30s_pct,
        "avg_view_percentage": avg_view_percentage,
        "avg_view_duration_sec": avg_view_duration_sec,
    }


def _discover_target_videos(
    *,
    channel_id: str | None,
    mock: bool,
    runs_dir: Path,
    db_path: str | Path | None,
) -> list[tuple[str, str, str]]:
    """Devuelve lista de `(job_id, channel_id, youtube_video_id)` elegibles para sincronizar."""
    all_jobs = list_jobs(db_path=db_path)
    if channel_id:
        all_jobs = [j for j in all_jobs if j.get("channel_id") == channel_id]

    uploaded: list[tuple[str, str, str]] = []
    fallback_for_mock: list[tuple[str, str, str]] = []

    for job in all_jobs:
        jid = str(job["job_id"])
        cid = str(job["channel_id"])
        meta = _try_load_model(MetadataDocument, runs_dir / jid / METADATA_FILENAME)
        if meta is not None and meta.youtube_video_id:
            uploaded.append((jid, cid, meta.youtube_video_id))
        elif mock:
            fallback_for_mock.append((jid, cid, f"mock_{jid}"))

    if uploaded:
        return uploaded
    if mock:
        return fallback_for_mock
    return []


def sync_metrics(
    *,
    channel_id: str | None = None,
    mock: bool = False,
    runs_dir: str | Path = "runs",
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
    db_path: str | Path | None = None,
    analytics_service_factory: Callable[[str], Any] | None = None,
) -> SyncMetricsResult:
    """Sincroniza métricas de YouTube Analytics (o datos `--mock`) hacia SQLite `video_metrics`."""
    logger = get_logger(__name__)
    init_db(db_path)

    runs_root = Path(runs_dir)
    targets = _discover_target_videos(
        channel_id=channel_id,
        mock=mock,
        runs_dir=runs_root,
        db_path=db_path,
    )

    if not targets:
        logger.info("No se encontraron videos con `youtube_video_id` para sincronizar.")
        return SyncMetricsResult(synced=[], errors=[], mocked=mock)

    services_by_channel: dict[str, Any] = {}
    synced: list[SyncedMetricRecord] = []
    errors: list[tuple[str, str]] = []
    fetched_at = datetime.now(timezone.utc).isoformat()

    for job_id, cid, yt_video_id in targets:
        duration_sec = _get_video_duration_sec(runs_root / job_id)
        try:
            if mock:
                data = generate_mock_metrics(
                    channel_id=cid,
                    job_id=job_id,
                    youtube_video_id=yt_video_id,
                    duration_sec=duration_sec,
                )
            else:
                if cid not in services_by_channel:
                    factory = analytics_service_factory or (
                        lambda ch: authenticate_youtube_analytics(ch, credentials_dir=credentials_dir)
                    )
                    services_by_channel[cid] = factory(cid)
                data = fetch_video_metrics_from_api(
                    services_by_channel[cid],
                    yt_video_id,
                    duration_sec=duration_sec,
                )

            upsert_video_metrics(
                yt_video_id,
                job_id,
                views=data["views"],
                impressions=data["impressions"],
                ctr_pct=data["ctr_pct"],
                retention_30s_pct=data["retention_30s_pct"],
                avg_view_percentage=data["avg_view_percentage"],
                avg_view_duration_sec=data["avg_view_duration_sec"],
                fetched_at=fetched_at,
                db_path=db_path,
            )

            synced.append(
                SyncedMetricRecord(
                    youtube_video_id=yt_video_id,
                    job_id=job_id,
                    channel_id=cid,
                    views=data["views"],
                    impressions=data["impressions"],
                    ctr_pct=data["ctr_pct"],
                    retention_30s_pct=data["retention_30s_pct"],
                    avg_view_percentage=data["avg_view_percentage"],
                    avg_view_duration_sec=data["avg_view_duration_sec"],
                    mocked=mock,
                )
            )
        except Exception as exc:
            logger.error("Error sincronizando métricas para job=%s (video=%s): %s", job_id, yt_video_id, exc)
            errors.append((job_id, str(exc)))

    return SyncMetricsResult(synced=synced, errors=errors, mocked=mock)


def _aggregate_dimension(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row[key])].append(row)

    aggregated: list[dict[str, Any]] = []
    for label, group in buckets.items():
        count = len(group)
        aggregated.append(
            {
                "label": label,
                "video_count": count,
                "total_views": sum(int(item["views"]) for item in group),
                "avg_ctr_pct": round(sum(float(item["ctr_pct"]) for item in group) / count, 2),
                "avg_retention_30s_pct": round(
                    sum(float(item["retention_30s_pct"]) for item in group) / count, 2
                ),
                "avg_view_percentage": round(
                    sum(float(item["avg_view_percentage"]) for item in group) / count, 2
                ),
                "avg_view_duration_sec": round(
                    sum(float(item["avg_view_duration_sec"]) for item in group) / count, 1
                ),
            }
        )

    aggregated.sort(
        key=lambda item: (item["avg_ctr_pct"], item["avg_retention_30s_pct"], item["video_count"]),
        reverse=True,
    )
    return aggregated


def build_experiments_summary(
    *,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Agrupa promedios de CTR, retención a 30s y vista promedio por canal, voz, miniatura y modo visual."""
    init_db(db_path)
    runs_root = Path(runs_dir)
    metric_rows = list_video_metrics(db_path=db_path)

    channel_cache: dict[str, ChannelConfig | None] = {}

    def _get_channel_cfg(cid: str) -> ChannelConfig | None:
        if cid not in channel_cache:
            try:
                cfg, _ = load_channel_config(cid, channels_dir=channels_dir)
                channel_cache[cid] = cfg
            except Exception:
                channel_cache[cid] = None
        return channel_cache[cid]

    enriched: list[dict[str, Any]] = []
    for row in metric_rows:
        cid = str(row.get("channel_id") or "unknown")
        jid = str(row["job_id"])
        cfg = _get_channel_cfg(cid)
        video_manifest = _try_load_model(VideoManifest, runs_root / jid / VIDEO_MANIFEST_FILENAME)

        voice = cfg.tts.voice if cfg is not None else "unknown"
        thumb_template = cfg.packaging.thumbnail_template if cfg is not None else "unknown"
        visual_mode = (
            video_manifest.visual_mode
            if video_manifest is not None
            else (cfg.visual.mode if cfg is not None else "unknown")
        )
        combo_label = f"{cid} · {voice} · {thumb_template} · {visual_mode}"

        enriched.append(
            {
                **row,
                "channel_id": cid,
                "voice": voice,
                "thumbnail_template": thumb_template,
                "visual_mode": visual_mode,
                "combination": combo_label,
            }
        )

    return {
        "total_videos": len(enriched),
        "by_channel": _aggregate_dimension(enriched, "channel_id"),
        "by_voice": _aggregate_dimension(enriched, "voice"),
        "by_thumbnail_template": _aggregate_dimension(enriched, "thumbnail_template"),
        "by_visual_mode": _aggregate_dimension(enriched, "visual_mode"),
        "by_combination": _aggregate_dimension(enriched, "combination"),
    }
