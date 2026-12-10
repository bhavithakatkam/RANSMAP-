"""
History API Routes for RanSMAP
Retrieves saved detection records and detailed timelines from SQLite.
"""
from typing import List
from fastapi import APIRouter, HTTPException
from backend.database import list_scans, get_scan_by_id
from backend.schemas import ScanHistoryItem, DetectionResponse

router = APIRouter(prefix="/api/history", tags=["History"])


@router.get("", response_model=List[ScanHistoryItem])
def get_all_scans(limit: int = 50):
    """Returns recent scans summary."""
    return list_scans(limit=max(1, min(limit, 500)))


@router.get("/{scan_id}", response_model=DetectionResponse)
def get_scan(scan_id: int):
    """Returns full scan details and timeline by ID."""
    scan = get_scan_by_id(scan_id)
    if not scan:
        raise HTTPException(status_code=404, detail=f"Scan ID {scan_id} not found.")
    return DetectionResponse(
        scan_id=scan["scan_id"],
        model_id=scan["model_id"],
        verdict=scan["verdict"],
        probability=scan["probability"],
        class_probs=scan["class_probs"],
        timeline=scan["timeline"],
        summary=scan["summary"],
        model_version_id=scan.get("model_version_id"),
        model_version_label=scan["model_id"],
        explanation=scan.get("explanation"),
        novelty=scan.get("novelty"),
    )
