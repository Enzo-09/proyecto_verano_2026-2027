"""Capa de persistencia local en SQLite para ejecuciones y fuentes procesadas."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

DEFAULT_DB_FILENAME = "yt_story_lab.db"
DB_ENV_VAR = "DATABASE_PATH"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL,
    source_type TEXT,
    source_id TEXT,
    status TEXT NOT NULL,
    current_stage TEXT,
    test_mode INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS processed_sources (
    source_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    processed_at TEXT NOT NULL,
    PRIMARY KEY (source_type, source_id, channel_id)
);

CREATE TABLE IF NOT EXISTS video_metrics (
    youtube_video_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    views INTEGER NOT NULL DEFAULT 0,
    impressions INTEGER NOT NULL DEFAULT 0,
    ctr_pct REAL NOT NULL DEFAULT 0.0,
    retention_30s_pct REAL NOT NULL DEFAULT 0.0,
    avg_view_percentage REAL NOT NULL DEFAULT 0.0,
    avg_view_duration_sec REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS upload_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    gcp_project_key TEXT NOT NULL,
    youtube_video_id TEXT,
    quota_units INTEGER NOT NULL DEFAULT 1650,
    uploaded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_upload_logs_channel_date
    ON upload_logs (channel_id, uploaded_at);

CREATE INDEX IF NOT EXISTS idx_upload_logs_project_date
    ON upload_logs (gcp_project_key, uploaded_at);

CREATE TABLE IF NOT EXISTS job_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL UNIQUE,
    channel_slug TEXT NOT NULL,
    batch_id TEXT,
    priority INTEGER NOT NULL DEFAULT 0,
    stage_next TEXT NOT NULL DEFAULT 'script',
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_job_queue_status_priority
    ON job_queue (status, priority, id);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Devuelve la ruta al archivo SQLite (argumento explícito, .env o default)."""
    if db_path is not None:
        return Path(db_path)
    load_dotenv()
    return Path(os.getenv(DB_ENV_VAR, DEFAULT_DB_FILENAME))


@contextmanager
def _connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    resolved = get_db_path(db_path)
    if resolved.parent != Path("."):
        resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["test_mode"] = bool(data["test_mode"])
    return data


def init_db(db_path: str | Path | None = None) -> Path:
    """Inicializa la base de datos SQLite y crea las tablas si no existen."""
    resolved = get_db_path(db_path)
    with _connect(resolved) as conn:
        conn.executescript(SCHEMA_SQL)
    return resolved


def create_job(
    job_id: str,
    channel_id: str,
    *,
    source_type: str | None = None,
    source_id: str | None = None,
    status: str = "pending",
    current_stage: str | None = None,
    test_mode: bool = False,
    estimated_cost_usd: float = 0.0,
    error_message: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inserta un nuevo registro en la tabla `jobs` y devuelve su diccionario."""
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id,
                channel_id,
                source_type,
                source_id,
                status,
                current_stage,
                test_mode,
                estimated_cost_usd,
                created_at,
                updated_at,
                error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                channel_id,
                source_type,
                source_id,
                status,
                current_stage,
                int(test_mode),
                estimated_cost_usd,
                now,
                now,
                error_message,
            ),
        )
    job = get_job(job_id, db_path=db_path)
    assert job is not None
    return job


def get_job(job_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Obtiene un job por `job_id`, o `None` si no existe."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row is not None else None


def list_jobs(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Lista todos los jobs registrados en SQLite ordenados del más reciente al más antiguo."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC, job_id DESC"
        ).fetchall()
    return [_row_to_job(row) for row in rows]


def delete_jobs_by_ids(
    job_ids: list[str] | tuple[str, ...] | set[str],
    *,
    db_path: str | Path | None = None,
) -> int:
    """Elimina los jobs indicados de `jobs`, `job_queue` y `video_metrics` en una transacción."""
    unique_ids = [str(jid) for jid in dict.fromkeys(job_ids) if str(jid).strip()]
    if not unique_ids:
        return 0
    placeholders = ", ".join("?" for _ in unique_ids)
    with _connect(db_path) as conn:
        conn.execute(
            f"DELETE FROM job_queue WHERE job_id IN ({placeholders})",
            unique_ids,
        )
        conn.execute(
            f"DELETE FROM video_metrics WHERE job_id IN ({placeholders})",
            unique_ids,
        )
        cursor = conn.execute(
            f"DELETE FROM jobs WHERE job_id IN ({placeholders})",
            unique_ids,
        )
        return int(cursor.rowcount)


def count_jobs_by_channel(channel_id: str, db_path: str | Path | None = None) -> int:
    """Devuelve la cantidad de jobs registrados en SQLite para un canal dado."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM jobs WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
    return int(row["cnt"]) if row is not None else 0


def update_job_stage(
    job_id: str,
    *,
    status: str | None = None,
    current_stage: str | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    estimated_cost_usd: float | None = None,
    error_message: str | None = None,
    clear_error: bool = False,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Actualiza el estado, etapa u otros metadatos de un job existente."""
    updates: dict[str, Any] = {"updated_at": _utc_now_iso()}
    if status is not None:
        updates["status"] = status
    if current_stage is not None:
        updates["current_stage"] = current_stage
    if source_type is not None:
        updates["source_type"] = source_type
    if source_id is not None:
        updates["source_id"] = source_id
    if estimated_cost_usd is not None:
        updates["estimated_cost_usd"] = estimated_cost_usd
    if clear_error:
        updates["error_message"] = None
    elif error_message is not None:
        updates["error_message"] = error_message

    assignments = ", ".join(f"{column} = ?" for column in updates)
    values = list(updates.values()) + [job_id]

    with _connect(db_path) as conn:
        cursor = conn.execute(f"UPDATE jobs SET {assignments} WHERE job_id = ?", values)
        if cursor.rowcount == 0:
            raise KeyError(f"Job no encontrado: {job_id}")

    job = get_job(job_id, db_path=db_path)
    assert job is not None
    return job


def is_source_processed(
    source_type: str,
    source_id: str,
    channel_id: str,
    db_path: str | Path | None = None,
) -> bool:
    """Devuelve True si la combinación `(source_type, source_id, channel_id)` ya fue procesada."""
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT 1 FROM processed_sources
            WHERE source_type = ? AND source_id = ? AND channel_id = ?
            """,
            (source_type, source_id, channel_id),
        ).fetchone()
    return row is not None


def get_processed_source_ids(
    source_type: str,
    *,
    channel_id: str | None = None,
    db_path: str | Path | None = None,
) -> set[str]:
    """Devuelve el conjunto de `source_id` ya procesados para `source_type` (y opcionalmente `channel_id`)."""
    with _connect(db_path) as conn:
        if channel_id is not None:
            rows = conn.execute(
                """
                SELECT source_id FROM processed_sources
                WHERE source_type = ? AND channel_id = ?
                """,
                (source_type, channel_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT source_id FROM processed_sources
                WHERE source_type = ?
                """,
                (source_type,),
            ).fetchall()
    return {str(row["source_id"]) for row in rows}


def mark_source_processed(
    source_type: str,
    source_id: str,
    channel_id: str,
    db_path: str | Path | None = None,
) -> None:
    """Registra una fuente como procesada de forma idempotente."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO processed_sources (
                source_type,
                source_id,
                channel_id,
                processed_at
            ) VALUES (?, ?, ?, ?)
            """,
            (source_type, source_id, channel_id, _utc_now_iso()),
        )


def upsert_video_metrics(
    youtube_video_id: str,
    job_id: str,
    *,
    views: int = 0,
    impressions: int = 0,
    ctr_pct: float = 0.0,
    retention_30s_pct: float = 0.0,
    avg_view_percentage: float = 0.0,
    avg_view_duration_sec: float = 0.0,
    fetched_at: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inserta o actualiza las métricas de YouTube Analytics para un video."""
    ts = fetched_at or _utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO video_metrics (
                youtube_video_id,
                job_id,
                fetched_at,
                views,
                impressions,
                ctr_pct,
                retention_30s_pct,
                avg_view_percentage,
                avg_view_duration_sec
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(youtube_video_id) DO UPDATE SET
                job_id = excluded.job_id,
                fetched_at = excluded.fetched_at,
                views = excluded.views,
                impressions = excluded.impressions,
                ctr_pct = excluded.ctr_pct,
                retention_30s_pct = excluded.retention_30s_pct,
                avg_view_percentage = excluded.avg_view_percentage,
                avg_view_duration_sec = excluded.avg_view_duration_sec
            """,
            (
                youtube_video_id,
                job_id,
                ts,
                int(views),
                int(impressions),
                float(ctr_pct),
                float(retention_30s_pct),
                float(avg_view_percentage),
                float(avg_view_duration_sec),
            ),
        )
    row = get_video_metrics(youtube_video_id, db_path=db_path)
    assert row is not None
    return row


def get_video_metrics(
    youtube_video_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Obtiene las métricas registradas para un `youtube_video_id`, o `None`."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM video_metrics WHERE youtube_video_id = ?",
            (youtube_video_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_video_metrics(
    *,
    channel_id: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Lista las métricas de videos registradas, con filtro opcional por `channel_id`."""
    with _connect(db_path) as conn:
        if channel_id is not None:
            rows = conn.execute(
                """
                SELECT vm.*, j.channel_id
                FROM video_metrics vm
                LEFT JOIN jobs j ON j.job_id = vm.job_id
                WHERE j.channel_id = ?
                ORDER BY vm.fetched_at DESC, vm.job_id DESC
                """,
                (channel_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT vm.*, j.channel_id
                FROM video_metrics vm
                LEFT JOIN jobs j ON j.job_id = vm.job_id
                ORDER BY vm.fetched_at DESC, vm.job_id DESC
                """
            ).fetchall()
    return [dict(row) for row in rows]


def record_upload_log(
    job_id: str,
    channel_id: str,
    gcp_project_key: str,
    *,
    youtube_video_id: str | None = None,
    quota_units: int = 1650,
    uploaded_at: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Registra una subida exitosa en `upload_logs` para contabilidad de cuota diaria."""
    ts = uploaded_at or _utc_now_iso()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO upload_logs (
                job_id,
                channel_id,
                gcp_project_key,
                youtube_video_id,
                quota_units,
                uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                channel_id,
                gcp_project_key,
                youtube_video_id,
                int(quota_units),
                ts,
            ),
        )
        row_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM upload_logs WHERE id = ?", (row_id,)).fetchone()
    assert row is not None
    return dict(row)


def get_daily_upload_stats(
    *,
    day_utc: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Devuelve conteo de subidas y unidades de cuota del día UTC agrupadas por canal y proyecto GCP."""
    target_day = day_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    by_channel: dict[str, dict[str, int]] = {}
    by_project: dict[str, dict[str, int]] = {}

    with _connect(db_path) as conn:
        channel_rows = conn.execute(
            """
            SELECT
                channel_id,
                COUNT(*) AS uploads,
                COALESCE(SUM(quota_units), 0) AS quota_units
            FROM upload_logs
            WHERE substr(uploaded_at, 1, 10) = ?
            GROUP BY channel_id
            """,
            (target_day,),
        ).fetchall()
        for row in channel_rows:
            by_channel[str(row["channel_id"])] = {
                "uploads": int(row["uploads"]),
                "quota_units": int(row["quota_units"]),
            }

        project_rows = conn.execute(
            """
            SELECT
                gcp_project_key,
                COUNT(*) AS uploads,
                COALESCE(SUM(quota_units), 0) AS quota_units
            FROM upload_logs
            WHERE substr(uploaded_at, 1, 10) = ?
            GROUP BY gcp_project_key
            """,
            (target_day,),
        ).fetchall()
        for row in project_rows:
            by_project[str(row["gcp_project_key"])] = {
                "uploads": int(row["uploads"]),
                "quota_units": int(row["quota_units"]),
            }

    return {
        "date_utc": target_day,
        "by_channel": by_channel,
        "by_project": by_project,
    }


def list_upload_logs(
    *,
    limit: int = 50,
    channel_id: str | None = None,
    gcp_project_key: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Lista registros recientes de `upload_logs` con filtros opcionales."""
    clauses: list[str] = []
    params: list[Any] = []
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(channel_id)
    if gcp_project_key is not None:
        clauses.append("gcp_project_key = ?")
        params.append(gcp_project_key)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, int(limit)))

    with _connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM upload_logs
            {where_sql}
            ORDER BY uploaded_at DESC, id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Cola persistente de trabajos (`job_queue`) y recuperación ante reinicios
# ---------------------------------------------------------------------------


def enqueue_job_queue_item(
    job_id: str,
    channel_slug: str,
    *,
    batch_id: str | None = None,
    priority: int = 0,
    stage_next: str = "script",
    status: str = "queued",
    error: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inserta o actualiza un ítem en la tabla persistente `job_queue`."""
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO job_queue (
                job_id,
                channel_slug,
                batch_id,
                priority,
                stage_next,
                status,
                error,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                channel_slug = excluded.channel_slug,
                batch_id = excluded.batch_id,
                priority = excluded.priority,
                stage_next = excluded.stage_next,
                status = excluded.status,
                error = excluded.error,
                updated_at = excluded.updated_at
            """,
            (
                job_id,
                channel_slug,
                batch_id,
                int(priority),
                stage_next,
                status,
                error,
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM job_queue WHERE job_id = ?", (job_id,)).fetchone()
    assert row is not None
    return dict(row)


def get_job_queue_item(
    job_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Obtiene un ítem de `job_queue` por `job_id`, o `None` si no existe."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM job_queue WHERE job_id = ?", (job_id,)).fetchone()
    return dict(row) if row is not None else None


def update_job_queue_item(
    job_id: str,
    *,
    stage_next: str | None = None,
    status: str | None = None,
    error: str | None = None,
    clear_error: bool = False,
    priority: int | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Actualiza campos de un ítem existente en `job_queue`; devuelve `None` si no existe."""
    updates: dict[str, Any] = {"updated_at": _utc_now_iso()}
    if stage_next is not None:
        updates["stage_next"] = stage_next
    if status is not None:
        updates["status"] = status
    if priority is not None:
        updates["priority"] = int(priority)
    if clear_error:
        updates["error"] = None
    elif error is not None:
        updates["error"] = error

    assignments = ", ".join(f"{column} = ?" for column in updates)
    values = list(updates.values()) + [job_id]

    with _connect(db_path) as conn:
        cursor = conn.execute(f"UPDATE job_queue SET {assignments} WHERE job_id = ?", values)
        if cursor.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM job_queue WHERE job_id = ?", (job_id,)).fetchone()
    return dict(row) if row is not None else None


def list_job_queue_items(
    *,
    statuses: list[str] | tuple[str, ...] | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Lista ítems de `job_queue` ordenados por `priority ASC, id ASC`."""
    with _connect(db_path) as conn:
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            rows = conn.execute(
                f"""
                SELECT * FROM job_queue
                WHERE status IN ({placeholders})
                ORDER BY priority ASC, id ASC
                """,
                list(statuses),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM job_queue
                ORDER BY priority ASC, id ASC
                """
            ).fetchall()
    return [dict(row) for row in rows]


def recover_interrupted_queue_items(
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Recupera ítems que quedaron en `status='running'` tras un cierre inesperado -> `queued`."""
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        running_rows = conn.execute(
            """
            SELECT * FROM job_queue
            WHERE status = 'running'
            ORDER BY priority ASC, id ASC
            """
        ).fetchall()
        if not running_rows:
            return []

        recovered_ids = [str(row["job_id"]) for row in running_rows]
        placeholders = ", ".join("?" for _ in recovered_ids)
        conn.execute(
            f"""
            UPDATE job_queue
            SET status = 'queued', updated_at = ?
            WHERE job_id IN ({placeholders})
            """,
            [now, *recovered_ids],
        )
        conn.execute(
            f"""
            UPDATE jobs
            SET status = 'queued', updated_at = ?
            WHERE job_id IN ({placeholders}) AND status = 'running'
            """,
            [now, *recovered_ids],
        )
        refreshed = conn.execute(
            f"""
            SELECT * FROM job_queue
            WHERE job_id IN ({placeholders})
            ORDER BY priority ASC, id ASC
            """,
            recovered_ids,
        ).fetchall()
    return [dict(row) for row in refreshed]
