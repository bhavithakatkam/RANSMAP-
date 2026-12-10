"""Fleet-wide security analytics endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Query

from backend.database import get_analytics_overview

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


@router.get("/overview")
def analytics_overview(days: int = Query(14, ge=1, le=90)):
    """Aggregate scan trends, verdict mix, novel-pattern counts, and sources."""
    return get_analytics_overview(days=days)
