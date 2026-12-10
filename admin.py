"""Local administration routes: audit trail, datasets, models, and system dashboard."""
from __future__ import annotations

import platform
import sys
import time
from datetime import datetime
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.access import (
    require_admin,
    request_ip,
    user_summary,
)
from backend.config import (
    DATABASE_PATH,
    SAVED_MODELS_DIR,
)
from backend.database import (
    add_audit,
    get_active_model_version,
    get_dashboard_stats,
    list_audit_logs,
    list_datasets,
    list_scans,
    list_training_jobs,
)
from backend.model_registry import (
    ModelRegistryError,
    activate_version,
    list_versions_for_api,
    rollback_version,
)
from backend.schemas import ModelActionRequest

router = APIRouter(prefix="/api/admin", tags=["Administration"])
_STARTED_AT = time.time()


@router.get("/audit")
def admin_audit_logs(limit: int = 100, admin: Dict[str, Any] = Depends(require_admin)):
    return {"logs": list_audit_logs(limit=max(1, min(limit, 500)))}


@router.get("/models")
def admin_list_models(admin: Dict[str, Any] = Depends(require_admin)):
    active = get_active_model_version()
    return {
        "models": list_versions_for_api(),
        "active_model_id": active["id"] if active else None,
    }


@router.post("/models/{version_id}/activate")
def admin_activate_model(
    version_id: int,
    payload: ModelActionRequest,
    request: Request,
    admin: Dict[str, Any] = Depends(require_admin),
):
    try:
        activated = activate_version(
            version_id,
            actor=user_summary(admin),
            notes=payload.notes or f"Activated by {admin.get('username')}",
        )
    except ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # model loading errors should not 500 opaquely
        raise HTTPException(status_code=500, detail=f"Model activation failed: {exc}")
    add_audit(
        user_summary(admin),
        "model.activated",
        target_type="model",
        target_id=str(version_id),
        details={"version_label": activated.get("version_label"), "notes": payload.notes},
        ip=request_ip(request),
    )
    return {
        "model": activated,
        "message": f"Activated {activated.get('version_label') or f'model #{version_id}'}",
    }


@router.post("/models/rollback")
def admin_rollback_model(
    payload: ModelActionRequest,
    request: Request,
    admin: Dict[str, Any] = Depends(require_admin),
):
    try:
        rolled_back = rollback_version(
            actor=user_summary(admin),
            notes=payload.notes or f"Rollback by {admin.get('username')}",
        )
    except ModelRegistryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model rollback failed: {exc}")
    add_audit(
        user_summary(admin),
        "model.rollback",
        target_type="model",
        target_id=str(rolled_back.get("id")),
        details={"version_label": rolled_back.get("version_label"), "notes": payload.notes},
        ip=request_ip(request),
    )
    return {
        "model": rolled_back,
        "message": f"Rolled back to {rolled_back.get('version_label') or rolled_back.get('id')}",
    }


@router.get("/dashboard")
def admin_dashboard(admin: Dict[str, Any] = Depends(require_admin)):
    stats = get_dashboard_stats()
    active = get_active_model_version()
    db_size = DATABASE_PATH.stat().st_size if DATABASE_PATH.exists() else 0
    try:
        from backend.predictor import _predictor

        predictor_loaded = _predictor is not None
    except Exception:
        predictor_loaded = False

    return {
        "system": {
            "access_mode": "direct-local",
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "uptime_seconds": int(time.time() - _STARTED_AT),
            "database_size_bytes": db_size,
            "saved_models_dir": str(SAVED_MODELS_DIR),
            "predictor_loaded": predictor_loaded,
            "active_model": active,
            "server_time": datetime.now().isoformat(timespec="seconds"),
        },
        "stats": stats,
        "recent_scans": list_scans(limit=10),
        "recent_audit": list_audit_logs(limit=15),
        "pending_datasets": [
            {key: value for key, value in dataset.items() if key != "file_path"}
            for dataset in list_datasets(status="pending", limit=10)
        ],
        "recent_jobs": list_training_jobs(limit=10),
        "models": list_versions_for_api(),
    }
