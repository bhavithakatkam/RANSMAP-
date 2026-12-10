"""PDF report download routes."""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from backend.access import get_current_user, request_ip, user_summary
from backend.database import add_audit, get_model_version, get_scan_by_id
from backend.reports import generate_scan_report_pdf

router = APIRouter(prefix="/api/reports", tags=["Reports"])


def _build_report(scan_id: int, user: Dict[str, Any], request: Request) -> Response:
    scan = get_scan_by_id(scan_id)
    if not scan:
        raise HTTPException(status_code=404, detail=f"Scan ID {scan_id} not found")

    version_label = scan.get("model_id") or ""
    if scan.get("model_version_id"):
        version = get_model_version(int(scan["model_version_id"]))
        if version:
            version_label = version["version_label"]
    analyst = user.get("display_name") or user.get("username") or "Researcher"

    try:
        pdf = generate_scan_report_pdf(
            scan,
            analyst_name=analyst,
            model_version_label=version_label,
        )
    except ModuleNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="PDF reporting dependency is unavailable. Install reportlab from requirements.txt.",
        ) from exc

    add_audit(
        user_summary(user),
        "report.downloaded",
        target_type="scan",
        target_id=str(scan_id),
        details={"format": "pdf", "bytes": len(pdf)},
        ip=request_ip(request),
    )
    filename = f"ransmap_scan_{scan_id}_report.pdf"
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
            "X-Report-Scan-Id": str(scan_id),
        },
    )


@router.get("/{scan_id}.pdf")
def download_scan_report(
    scan_id: int,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
):
    return _build_report(scan_id, user, request)


@router.get("/{scan_id}")
def download_scan_report_alias(
    scan_id: int,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
):
    return _build_report(scan_id, user, request)
