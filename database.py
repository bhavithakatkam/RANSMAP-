"""
SQLite persistence layer for RanSMAP.

The original scan-history API is preserved. Additive tables and migrations add
audit logging, model versioning, dataset approval, and retraining.
"""
import json
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional

from backend.config import DATABASE_PATH


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DATABASE_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def _safe_json_load(value: Optional[str], default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _json_dump(value: Any) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, default=str)


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row["name"] == column for row in rows)


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if not _has_column(conn, table, column):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def init_db() -> None:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source_name TEXT NOT NULL,
                model_id TEXT NOT NULL,
                verdict TEXT NOT NULL,
                probability REAL NOT NULL,
                class_probs_json TEXT NOT NULL,
                timeline_json TEXT NOT NULL,
                summary_json TEXT NOT NULL
            )
        """)
        # Additive scan metadata migrations. Existing rows keep NULL defaults.
        _ensure_column(conn, "scans", "model_version_id", "INTEGER")
        _ensure_column(conn, "scans", "user_id", "INTEGER")
        _ensure_column(conn, "scans", "source_type", "TEXT DEFAULT 'upload'")
        _ensure_column(conn, "scans", "is_demo", "INTEGER DEFAULT 0")
        _ensure_column(conn, "scans", "explanation_json", "TEXT")
        _ensure_column(conn, "scans", "novelty_json", "TEXT")
        _ensure_column(conn, "scans", "shap_explanation_json", "TEXT")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor_id INTEGER,
                actor_username TEXT,
                action TEXT NOT NULL,
                target_type TEXT,
                target_id TEXT,
                details_json TEXT,
                ip TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs(timestamp)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version_label TEXT NOT NULL UNIQUE,
                model_dir TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'staged'
                    CHECK (status IN ('active', 'archived', 'staged', 'failed')),
                mode TEXT NOT NULL DEFAULT 'binary',
                metrics_json TEXT,
                meta_json TEXT,
                checksum TEXT,
                created_at TEXT NOT NULL,
                created_by INTEGER,
                created_by_name TEXT,
                notes TEXT,
                parent_version_id INTEGER,
                training_job_id INTEGER
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                version TEXT NOT NULL DEFAULT '1.0',
                label TEXT NOT NULL,
                description TEXT,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'rejected', 'archived')),
                file_path TEXT NOT NULL,
                original_filename TEXT,
                checksum TEXT,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                sample_count INTEGER NOT NULL DEFAULT 0,
                submitted_by INTEGER,
                submitted_by_name TEXT,
                created_at TEXT NOT NULL,
                reviewed_by INTEGER,
                reviewed_by_name TEXT,
                reviewed_at TEXT,
                review_notes TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued'
                    CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
                progress INTEGER NOT NULL DEFAULT 0,
                message TEXT,
                log_text TEXT,
                created_by INTEGER,
                created_by_name TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                model_version_id INTEGER,
                metrics_json TEXT,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_timestamp ON scans(timestamp)")
        conn.commit()


# ---------------------------------------------------------------------------
# Scan history (existing API, extended additively)
# ---------------------------------------------------------------------------
def insert_scan(
    source_name: str,
    model_id: str,
    verdict: str,
    probability: float,
    class_probs: Dict[str, float],
    timeline: Dict[str, Any],
    summary: Dict[str, Any],
    *,
    model_version_id: Optional[int] = None,
    user_id: Optional[int] = None,
    explanation: Optional[Dict[str, Any]] = None,
    novelty: Optional[Dict[str, Any]] = None,
    source_type: str = "upload",
    is_demo: bool = False,
) -> int:
    timestamp = now_str()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO scans (
                timestamp, source_name, model_id, verdict, probability,
                class_probs_json, timeline_json, summary_json,
                model_version_id, user_id, explanation_json, novelty_json,
                source_type, is_demo
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            source_name,
            model_id,
            verdict,
            probability,
            json.dumps(class_probs),
            json.dumps(timeline),
            json.dumps(summary),
            model_version_id,
            user_id,
            _json_dump(explanation),
            _json_dump(novelty),
            source_type,
            1 if is_demo else 0,
        ))
        conn.commit()
        return cursor.lastrowid


def list_scans(limit: int = 50, include_demo: bool = True) -> List[Dict[str, Any]]:
    query = """
        SELECT id, timestamp, source_name, verdict, probability, model_id,
               model_version_id, source_type, is_demo,
               CASE WHEN novelty_json IS NOT NULL THEN 1 ELSE 0 END AS has_novelty
        FROM scans
    """
    params: List[Any] = []
    if not include_demo:
        query += " WHERE is_demo = 0"
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [
            {
                "scan_id": row["id"],
                "timestamp": row["timestamp"],
                "source_name": row["source_name"],
                "verdict": row["verdict"],
                "probability": float(row["probability"]),
                "model_id": row["model_id"],
                "model_version_id": row["model_version_id"],
                "source_type": row["source_type"] or "upload",
                "is_demo": bool(row["is_demo"]),
                "has_novelty": bool(row["has_novelty"]),
            }
            for row in rows
        ]


def get_scan_by_id(scan_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if not row:
            return None
        return {
            "scan_id": row["id"],
            "timestamp": row["timestamp"],
            "source_name": row["source_name"],
            "model_id": row["model_id"],
            "model_version_id": row["model_version_id"],
            "user_id": row["user_id"],
            "source_type": row["source_type"] or "upload",
            "is_demo": bool(row["is_demo"]),
            "verdict": row["verdict"],
            "probability": float(row["probability"]),
            "class_probs": _safe_json_load(row["class_probs_json"], {}),
            "timeline": _safe_json_load(row["timeline_json"], {}),
            "summary": _safe_json_load(row["summary_json"], {}),
            "explanation": _safe_json_load(row["explanation_json"]),
            "novelty": _safe_json_load(row["novelty_json"]),
            "shap_explanation": _safe_json_load(row["shap_explanation_json"]) if "shap_explanation_json" in row.keys() else None,
        }


def save_scan_shap_explanation(scan_id: int, shap_explanation: Dict[str, Any]) -> None:
    with get_connection() as conn:
        _ensure_column(conn, "scans", "shap_explanation_json", "TEXT")
        conn.execute(
            "UPDATE scans SET shap_explanation_json = ? WHERE id = ?",
            (_json_dump(shap_explanation), int(scan_id)),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------
def add_audit(
    actor: Optional[Dict[str, Any]],
    action: str,
    target_type: str = "",
    target_id: str = "",
    details: Optional[Dict[str, Any]] = None,
    ip: str = "",
) -> int:
    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO audit_logs (
                timestamp, actor_id, actor_username, action, target_type,
                target_id, details_json, ip
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            now_str(),
            (actor or {}).get("id"),
            (actor or {}).get("username"),
            action,
            target_type,
            str(target_id) if target_id is not None else None,
            _json_dump(details),
            ip,
        ))
        conn.commit()
        return cursor.lastrowid


def list_audit_logs(limit: int = 100) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "actor_id": row["actor_id"],
                "actor_username": row["actor_username"],
                "action": row["action"],
                "target_type": row["target_type"],
                "target_id": row["target_id"],
                "details": _safe_json_load(row["details_json"], {}),
                "ip": row["ip"],
            }
            for row in rows
        ]


# ---------------------------------------------------------------------------
# Model versions
# ---------------------------------------------------------------------------
def _model_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "version_label": row["version_label"],
        "model_dir": row["model_dir"],
        "status": row["status"],
        "mode": row["mode"],
        "metrics": _safe_json_load(row["metrics_json"], {}),
        "meta": _safe_json_load(row["meta_json"], {}),
        "checksum": row["checksum"],
        "created_at": row["created_at"],
        "created_by": row["created_by"],
        "created_by_name": row["created_by_name"],
        "notes": row["notes"],
        "parent_version_id": row["parent_version_id"],
        "training_job_id": row["training_job_id"],
    }


def insert_model_version(
    version_label: str,
    model_dir: str,
    status: str = "staged",
    mode: str = "binary",
    metrics: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
    checksum: str = "",
    created_by: Optional[int] = None,
    created_by_name: str = "",
    notes: str = "",
    parent_version_id: Optional[int] = None,
    training_job_id: Optional[int] = None,
) -> Dict[str, Any]:
    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO model_versions (
                version_label, model_dir, status, mode, metrics_json, meta_json,
                checksum, created_at, created_by, created_by_name, notes,
                parent_version_id, training_job_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            version_label,
            model_dir,
            status,
            mode,
            _json_dump(metrics),
            _json_dump(meta),
            checksum,
            now_str(),
            created_by,
            created_by_name,
            notes,
            parent_version_id,
            training_job_id,
        ))
        conn.commit()
        row = conn.execute("SELECT * FROM model_versions WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _model_row(row)


def list_model_versions() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
        return [_model_row(row) for row in rows]


def get_model_version(version_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE id = ?", (version_id,)).fetchone()
        return _model_row(row) if row else None


def get_active_model_version() -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM model_versions WHERE status = 'active' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return _model_row(row) if row else None


def set_active_model_version(version_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM model_versions WHERE id = ?", (version_id,)).fetchone()
        if not row:
            return None
        conn.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'active'")
        conn.execute("UPDATE model_versions SET status = 'active' WHERE id = ?", (version_id,))
        conn.commit()
        active = conn.execute("SELECT * FROM model_versions WHERE id = ?", (version_id,)).fetchone()
        return _model_row(active)


def update_model_version(version_id: int, **fields: Any) -> Optional[Dict[str, Any]]:
    allowed = {"status", "metrics_json", "notes", "checksum", "training_job_id"}
    updates = {key: value for key, value in fields.items() if key in allowed}
    if not updates:
        return get_model_version(version_id)
    assignments = ", ".join(f"{key} = ?" for key in updates)
    values = list(updates.values()) + [version_id]
    with get_connection() as conn:
        conn.execute(f"UPDATE model_versions SET {assignments} WHERE id = ?", values)
        conn.commit()
    return get_model_version(version_id)


def count_model_versions() -> int:
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) AS c FROM model_versions").fetchone()["c"])


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def _dataset_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "version": row["version"],
        "label": row["label"],
        "description": row["description"],
        "status": row["status"],
        "file_path": row["file_path"],
        "original_filename": row["original_filename"],
        "checksum": row["checksum"],
        "size_bytes": row["size_bytes"],
        "sample_count": row["sample_count"],
        "submitted_by": row["submitted_by"],
        "submitted_by_name": row["submitted_by_name"],
        "created_at": row["created_at"],
        "reviewed_by": row["reviewed_by"],
        "reviewed_by_name": row["reviewed_by_name"],
        "reviewed_at": row["reviewed_at"],
        "review_notes": row["review_notes"],
        "metadata": _safe_json_load(row["metadata_json"], {}),
    }


def insert_dataset(
    name: str,
    version: str,
    label: str,
    description: str,
    file_path: str,
    original_filename: str,
    checksum: str,
    size_bytes: int,
    sample_count: int,
    submitted_by: Optional[int],
    submitted_by_name: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO datasets (
                name, version, label, description, status, file_path,
                original_filename, checksum, size_bytes, sample_count,
                submitted_by, submitted_by_name, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            name,
            version,
            label,
            description,
            file_path,
            original_filename,
            checksum,
            size_bytes,
            sample_count,
            submitted_by,
            submitted_by_name,
            now_str(),
            _json_dump(metadata),
        ))
        conn.commit()
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _dataset_row(row)


def list_datasets(status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    query = "SELECT * FROM datasets"
    params: List[Any] = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [_dataset_row(row) for row in rows]


def get_dataset(dataset_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        return _dataset_row(row) if row else None


def update_dataset(dataset_id: int, **fields: Any) -> Optional[Dict[str, Any]]:
    allowed = {
        "status", "file_path", "reviewed_by", "reviewed_by_name",
        "reviewed_at", "review_notes", "metadata_json", "sample_count",
    }
    updates = {key: value for key, value in fields.items() if key in allowed}
    if not updates:
        return get_dataset(dataset_id)
    assignments = ", ".join(f"{key} = ?" for key in updates)
    values = list(updates.values()) + [dataset_id]
    with get_connection() as conn:
        conn.execute(f"UPDATE datasets SET {assignments} WHERE id = ?", values)
        conn.commit()
    return get_dataset(dataset_id)


def count_datasets(status: Optional[str] = None) -> int:
    with get_connection() as conn:
        if status:
            row = conn.execute("SELECT COUNT(*) AS c FROM datasets WHERE status = ?", (status,)).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS c FROM datasets").fetchone()
        return int(row["c"])


# ---------------------------------------------------------------------------
# Training jobs
# ---------------------------------------------------------------------------
def _job_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "dataset_id": row["dataset_id"],
        "status": row["status"],
        "progress": row["progress"],
        "message": row["message"],
        "log": row["log_text"] or "",
        "created_by": row["created_by"],
        "created_by_name": row["created_by_name"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "model_version_id": row["model_version_id"],
        "metrics": _safe_json_load(row["metrics_json"], {}),
    }


def create_training_job(
    dataset_id: int,
    created_by: Optional[int],
    created_by_name: str,
    message: str = "Queued for automatic retraining",
) -> Dict[str, Any]:
    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO training_jobs (
                dataset_id, status, progress, message, log_text,
                created_by, created_by_name, created_at
            ) VALUES (?, 'queued', 0, ?, '', ?, ?, ?)
        """, (dataset_id, message, created_by, created_by_name, now_str()))
        conn.commit()
        row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _job_row(row)


def update_training_job(job_id: int, **fields: Any) -> Optional[Dict[str, Any]]:
    allowed = {
        "status", "progress", "message", "log_text", "started_at",
        "finished_at", "model_version_id", "metrics_json",
    }
    updates = {key: value for key, value in fields.items() if key in allowed}
    if not updates:
        return get_training_job(job_id)
    assignments = ", ".join(f"{key} = ?" for key in updates)
    values = list(updates.values()) + [job_id]
    with get_connection() as conn:
        conn.execute(f"UPDATE training_jobs SET {assignments} WHERE id = ?", values)
        conn.commit()
    return get_training_job(job_id)


def get_training_job(job_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
        return _job_row(row) if row else None


def list_training_jobs(limit: int = 25, status: Optional[str] = None) -> List[Dict[str, Any]]:
    query = "SELECT * FROM training_jobs"
    params: List[Any] = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [_job_row(row) for row in rows]


def claim_next_training_job() -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM training_jobs WHERE status = 'queued' ORDER BY id ASC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        conn.execute("""
            UPDATE training_jobs
            SET status = 'running', progress = 1, started_at = ?,
                message = 'Initializing retraining pipeline'
            WHERE id = ? AND status = 'queued'
        """, (now_str(), row["id"]))
        conn.commit()
        return get_training_job(row["id"])


def recover_interrupted_jobs() -> int:
    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE training_jobs
            SET status = 'failed', finished_at = ?,
                message = 'Server restarted while this job was running. Re-submit the dataset to retry.'
            WHERE status IN ('running', 'queued')
        """, (now_str(),))
        conn.commit()
        return cursor.rowcount


# ---------------------------------------------------------------------------
# Dashboard / analytics aggregates
# ---------------------------------------------------------------------------
def get_dashboard_stats() -> Dict[str, Any]:
    since_24h = (datetime.now() - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
    since_7d = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        total_scans = int(conn.execute(
            "SELECT COUNT(*) AS c FROM scans WHERE is_demo = 0"
        ).fetchone()["c"])
        scans_24h = int(conn.execute(
            "SELECT COUNT(*) AS c FROM scans WHERE timestamp >= ? AND is_demo = 0", (since_24h,)
        ).fetchone()["c"])
        ransomware = int(conn.execute(
            "SELECT COUNT(*) AS c FROM scans WHERE verdict = 'ransomware' AND is_demo = 0"
        ).fetchone()["c"])
        benign = int(conn.execute(
            "SELECT COUNT(*) AS c FROM scans WHERE verdict = 'benign' AND is_demo = 0"
        ).fetchone()["c"])
        novelty = int(conn.execute(
            "SELECT COUNT(*) AS c FROM scans WHERE novelty_json IS NOT NULL "
            "AND is_demo = 0 AND json_extract(novelty_json, '$.detected') = 1"
        ).fetchone()["c"]) if total_scans else 0
        models_total = int(conn.execute("SELECT COUNT(*) AS c FROM model_versions").fetchone()["c"])
        pending_datasets = int(conn.execute(
            "SELECT COUNT(*) AS c FROM datasets WHERE status = 'pending'"
        ).fetchone()["c"])
        jobs_running = int(conn.execute(
            "SELECT COUNT(*) AS c FROM training_jobs WHERE status IN ('queued', 'running')"
        ).fetchone()["c"])

        trend_rows = conn.execute("""
            SELECT substr(timestamp, 1, 10) AS day,
                   SUM(CASE WHEN verdict = 'ransomware' THEN 1 ELSE 0 END) AS ransomware,
                   SUM(CASE WHEN verdict = 'benign' THEN 1 ELSE 0 END) AS benign,
                   COUNT(*) AS total
            FROM scans
            WHERE timestamp >= ? AND is_demo = 0
            GROUP BY substr(timestamp, 1, 10)
            ORDER BY day ASC
        """, (since_7d,)).fetchall()

        model_usage_rows = conn.execute("""
            SELECT model_id, COUNT(*) AS count
            FROM scans
            WHERE is_demo = 0
            GROUP BY model_id
            ORDER BY count DESC
            LIMIT 10
        """).fetchall()

    return {
        "scans": {
            "total": total_scans,
            "last_24h": scans_24h,
            "ransomware": ransomware,
            "benign": benign,
            "novelty": novelty,
        },
        "models": {"total": models_total},
        "datasets": {"pending": pending_datasets},
        "jobs": {"active": jobs_running},
        "trend": [
            {
                "day": row["day"],
                "total": int(row["total"]),
                "ransomware": int(row["ransomware"] or 0),
                "benign": int(row["benign"] or 0),
            }
            for row in trend_rows
        ],
        "model_usage": [
            {"model_id": row["model_id"], "count": int(row["count"])} for row in model_usage_rows
        ],
    }


def get_analytics_overview(days: int = 14) -> Dict[str, Any]:
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        totals = conn.execute("""
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN verdict = 'ransomware' THEN 1 ELSE 0 END) AS ransomware,
                   SUM(CASE WHEN verdict = 'benign' THEN 1 ELSE 0 END) AS benign,
                   AVG(probability) AS avg_confidence
            FROM scans
            WHERE is_demo = 0
        """).fetchone()
        novelty_count = int(conn.execute(
            "SELECT COUNT(*) AS c FROM scans WHERE novelty_json IS NOT NULL "
            "AND is_demo = 0 AND json_extract(novelty_json, '$.detected') = 1"
        ).fetchone()["c"])
        trend_rows = conn.execute("""
            SELECT substr(timestamp, 1, 10) AS day,
                   SUM(CASE WHEN verdict = 'ransomware' THEN 1 ELSE 0 END) AS ransomware,
                   SUM(CASE WHEN verdict = 'benign' THEN 1 ELSE 0 END) AS benign,
                   COUNT(*) AS total
            FROM scans
            WHERE timestamp >= ? AND is_demo = 0
            GROUP BY substr(timestamp, 1, 10)
            ORDER BY day ASC
        """, (since,)).fetchall()
        source_rows = conn.execute("""
            SELECT source_name, COUNT(*) AS count
            FROM scans
            WHERE is_demo = 0
            GROUP BY source_name
            ORDER BY count DESC
            LIMIT 8
        """).fetchall()
        model_rows = conn.execute("""
            SELECT model_id, COUNT(*) AS count
            FROM scans
            WHERE is_demo = 0
            GROUP BY model_id ORDER BY count DESC
        """).fetchall()

    def _int(value: Any) -> int:
        return int(value or 0)

    return {
        "totals": {
            "scans": _int(totals["total"]),
            "ransomware": _int(totals["ransomware"]),
            "benign": _int(totals["benign"]),
            "novelty": novelty_count,
            "avg_confidence": round(float(totals["avg_confidence"] or 0.0), 4),
        },
        "trend": [
            {
                "day": row["day"],
                "total": _int(row["total"]),
                "ransomware": _int(row["ransomware"]),
                "benign": _int(row["benign"]),
            }
            for row in trend_rows
        ],
        "top_sources": [
            {"source": row["source_name"], "count": _int(row["count"])} for row in source_rows
        ],
        "model_usage": [
            {"model_id": row["model_id"], "count": _int(row["count"])} for row in model_rows
        ],
    }
