"""Dataset submission, review, and automatic retraining routes."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from backend.access import (
    get_current_user,
    request_ip,
    require_admin,
    require_contributor,
    user_summary,
)
from backend.config import (
    APPROVED_DATASETS_DIR,
    EXPECTED_CSVS,
    MAX_FILE_SIZE,
    MAX_DATASET_ZIP_SIZE,
    PENDING_DATASETS_DIR,
    REJECTED_DATASETS_DIR,
    RESEARCH_DATASET_DIR,
    RETRAIN_ENABLED,
)
from backend.database import (
    add_audit,
    get_dataset,
    insert_dataset,
    list_datasets,
    list_training_jobs,
    update_dataset,
)
from backend.retraining import (
    DatasetValidationError,
    extract_dataset_zip,
    inspect_dataset_zip,
    start_retraining_job,
)
from backend.schemas import DatasetReviewRequest

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])
logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_upload(upload: UploadFile, target: Path) -> int:
    written = 0
    try:
        with target.open("wb") as buffer:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_DATASET_ZIP_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Dataset archive exceeds the "
                            f"{MAX_DATASET_ZIP_SIZE // (1024 * 1024)} MB limit"
                        ),
                    )
                buffer.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return written


def _safe_name(filename: str) -> str:
    name = Path(filename or "dataset.zip").name
    cleaned = "".join(char if char.isalnum() or char in "._-" else "-" for char in name)
    return cleaned[:120] or "dataset.zip"


def _slug(value: str, fallback: str = "update") -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in str(value or ""))
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned[:60].strip("-_") or fallback


def _save_csv_upload(upload: UploadFile, target: Path) -> int:
    """Streams a CSV upload to disk while enforcing the per-file size cap."""
    written = 0
    with target.open("wb") as buffer:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_FILE_SIZE:
                buffer.close()
                target.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"{upload.filename} exceeds the {MAX_FILE_SIZE // (1024 * 1024)} MB limit.",
                )
            buffer.write(chunk)
    return written


def _may_access(user: Dict[str, Any], dataset: Dict[str, Any]) -> bool:
    return user.get("role") == "admin" or dataset.get("submitted_by") == user.get("id")


def _public_dataset(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Expose submission metadata without leaking server filesystem paths."""
    public = {key: value for key, value in dataset.items() if key != "file_path"}
    metadata = dict(public.get("metadata") or {})
    metadata.pop("extracted_path", None)
    public["metadata"] = metadata
    return public


@router.get("")
def list_dataset_submissions(user: Dict[str, Any] = Depends(get_current_user)):
    datasets = list_datasets(limit=100)
    if user.get("role") != "admin":
        datasets = [dataset for dataset in datasets if dataset.get("submitted_by") == user.get("id")]
    return {"datasets": [_public_dataset(dataset) for dataset in datasets]}


@router.get("/jobs/recent")
def recent_training_jobs(
    limit: int = 20,
    user: Dict[str, Any] = Depends(require_admin),
):
    return {"jobs": list_training_jobs(limit=max(1, min(limit, 100)))}


@router.post("/submit-csvs")
async def submit_csv_execution(
    request: Request,
    files: List[UploadFile] = File(...),
    name: str = Form(...),
    version: str = Form("1.0"),
    label: str = Form(...),
    description: str = Form(""),
    user: Dict[str, Any] = Depends(require_contributor),
):
    """Accepts one execution's six CSV traces directly (no ZIP required)."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least the ata_write.csv trace")
    label = (label or "").strip().lower()
    if label not in {"benign", "ransomware"}:
        raise HTTPException(status_code=400, detail="Label must be 'benign' or 'ransomware'")
    name = (name or "").strip()[:200]
    if not name:
        raise HTTPException(status_code=400, detail="Dataset name is required")

    token = uuid.uuid4().hex[:12]
    staging = PENDING_DATASETS_DIR / f"{token}-csv"
    execution_dir = staging / f"execution-{token}"
    execution_dir.mkdir(parents=True, exist_ok=True)
    archive_path = PENDING_DATASETS_DIR / f"{token}-{_slug(name, 'execution')}.zip"
    channels = set()

    try:
        for upload in files:
            filename = Path(upload.filename or "").name.lower()
            for expected in EXPECTED_CSVS:
                if filename == expected or expected in filename:
                    _save_csv_upload(upload, execution_dir / expected)
                    channels.add(expected)
                    break

        if "ata_write.csv" not in channels:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Missing essential storage trace 'ata_write.csv'. "
                    "Upload the six RanSMAP CSVs: ata_read, ata_write, mem_read, "
                    "mem_write, mem_readwrite, mem_exec."
                ),
            )

        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for csv_name in sorted(channels):
                archive.write(execution_dir / csv_name, arcname=f"execution-{token}/{csv_name}")

        info = inspect_dataset_zip(archive_path)
        checksum = _sha256(archive_path)
        size_bytes = archive_path.stat().st_size
    except HTTPException:
        archive_path.unlink(missing_ok=True)
        raise
    except DatasetValidationError as exc:
        archive_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    dataset = insert_dataset(
        name=name,
        version=(version or "1.0").strip()[:40],
        label=label,
        description=(description or "").strip()[:2000],
        file_path=str(archive_path),
        original_filename=f"{_slug(name, 'execution')}.zip",
        checksum=checksum,
        size_bytes=size_bytes,
        sample_count=info["sample_count"],
        submitted_by=user.get("id"),
        submitted_by_name=user.get("display_name") or user.get("username") or "researcher",
        metadata={
            "source": "csv_upload",
            "channels": sorted(channels),
            "missing_channels": sorted(set(EXPECTED_CSVS) - channels),
            "csv_count": info["csv_count"],
            "file_count": info["file_count"],
            "uncompressed_bytes": info["uncompressed_bytes"],
        },
    )
    add_audit(
        user_summary(user),
        "dataset.submitted",
        target_type="dataset",
        target_id=str(dataset["id"]),
        details={
            "name": name,
            "label": label,
            "channels": sorted(channels),
            "sample_count": info["sample_count"],
        },
        ip=request_ip(request),
    )
    missing = sorted(set(EXPECTED_CSVS) - channels)
    suffix = f" Missing channels: {', '.join(missing)}." if missing else ""
    return {
        "dataset": _public_dataset(dataset),
        "message": (
            f"Trace set submitted with {len(channels)}/6 channels; "
            f"awaiting approval.{suffix}"
        ),
    }


@router.get("/{dataset_id}")
def dataset_detail(dataset_id: int, user: Dict[str, Any] = Depends(get_current_user)):
    dataset = get_dataset(dataset_id)
    if not dataset or not _may_access(user, dataset):
        raise HTTPException(status_code=404, detail="Dataset not found")
    jobs = [
        job for job in list_training_jobs(limit=25)
        if job.get("dataset_id") == dataset_id
    ]
    return {"dataset": _public_dataset(dataset), "jobs": jobs}


@router.post("/submit")
async def submit_dataset(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(...),
    version: str = Form("1.0"),
    label: str = Form(...),
    description: str = Form(""),
    user: Dict[str, Any] = Depends(require_contributor),
):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Upload a ZIP archive of labeled CSV execution folders")
    label = (label or "").strip().lower()
    if label not in {"benign", "ransomware"}:
        raise HTTPException(status_code=400, detail="Label must be 'benign' or 'ransomware'")
    name = (name or "").strip()[:200]
    if not name:
        raise HTTPException(status_code=400, detail="Dataset name is required")

    token = uuid.uuid4().hex[:12]
    target = PENDING_DATASETS_DIR / f"{token}-{_safe_name(file.filename or 'dataset.zip')}"
    try:
        size_bytes = _save_upload(file, target)
        info = inspect_dataset_zip(target)
        checksum = _sha256(target)
    except DatasetValidationError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        target.unlink(missing_ok=True)
        raise

    dataset = insert_dataset(
        name=name,
        version=(version or "1.0").strip()[:40],
        label=label,
        description=(description or "").strip()[:2000],
        file_path=str(target),
        original_filename=_safe_name(file.filename or "dataset.zip"),
        checksum=checksum,
        size_bytes=size_bytes,
        sample_count=info["sample_count"],
        submitted_by=user.get("id"),
        submitted_by_name=user.get("display_name") or user.get("username") or "",
        metadata={
            "csv_count": info["csv_count"],
            "file_count": info["file_count"],
            "uncompressed_bytes": info["uncompressed_bytes"],
        },
    )
    add_audit(
        user_summary(user),
        "dataset.submitted",
        target_type="dataset",
        target_id=str(dataset["id"]),
        details={
            "name": name,
            "label": label,
            "sample_count": info["sample_count"],
            "size_bytes": size_bytes,
        },
        ip=request_ip(request),
    )
    return {
        "dataset": _public_dataset(dataset),
        "message": f"Dataset submitted with {info['sample_count']} execution(s); awaiting approval.",
    }


@router.post("/{dataset_id}/approve")
def approve_dataset(
    dataset_id: int,
    payload: DatasetReviewRequest,
    request: Request,
    admin: Dict[str, Any] = Depends(require_admin),
):
    dataset = get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if dataset.get("status") != "pending":
        raise HTTPException(status_code=400, detail=f"Dataset is already {dataset.get('status')}")

    source = Path(dataset["file_path"])
    if not source.is_file():
        raise HTTPException(status_code=400, detail="Dataset archive is missing from disk")
    try:
        info = inspect_dataset_zip(source)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    destination = APPROVED_DATASETS_DIR / f"dataset-{dataset_id}-{source.name}"
    extraction_dir = (
        RESEARCH_DATASET_DIR
        / _slug(dataset.get("label") or "unlabeled", "unlabeled")
        / f"dataset-{dataset_id}-{_slug(dataset.get('name') or 'update')}"
    )
    if extraction_dir.exists():
        shutil.rmtree(extraction_dir, ignore_errors=True)
    try:
        extract_dataset_zip(source, extraction_dir)
    except DatasetValidationError as exc:
        shutil.rmtree(extraction_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        shutil.rmtree(extraction_dir, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail=f"Could not add approved traces to the working dataset: {exc}",
        )

    try:
        shutil.move(str(source), str(destination))
    except OSError as exc:
        shutil.rmtree(extraction_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Could not move approved dataset: {exc}")

    metadata = dict(dataset.get("metadata") or {})
    metadata["extracted_path"] = str(extraction_dir)
    metadata["dataset_executions_added"] = info["sample_count"]
    approved = update_dataset(
        dataset_id,
        status="approved",
        file_path=str(destination),
        metadata_json=json.dumps(metadata),
        sample_count=info["sample_count"],
        reviewed_by=admin.get("id"),
        reviewed_by_name=admin.get("display_name") or admin.get("username") or "",
        reviewed_at=_now(),
        review_notes=(payload.notes or "").strip()[:2000],
    )
    add_audit(
        user_summary(admin),
        "dataset.approved",
        target_type="dataset",
        target_id=str(dataset_id),
        details={
            "name": dataset.get("name"),
            "sample_count": info["sample_count"],
            "dataset_path": str(extraction_dir),
            "notes": payload.notes,
        },
        ip=request_ip(request),
    )

    if not RETRAIN_ENABLED:
        return {
            "dataset": _public_dataset(approved),
            "job": None,
            "message": (
                "Dataset approved and added to the working RanSMAP dataset. "
                "Automatic retraining is disabled (RANSMAP_RETRAIN_ENABLED=false)."
            ),
        }

    job = start_retraining_job(
        dataset_id,
        created_by=admin.get("id"),
        created_by_name=admin.get("display_name") or admin.get("username") or "admin",
    )
    add_audit(
        user_summary(admin),
        "retraining.queued",
        target_type="training_job",
        target_id=str(job["id"]),
        details={"dataset_id": dataset_id},
        ip=request_ip(request),
    )
    return {
        "dataset": _public_dataset(approved),
        "job": job,
        "message": "Dataset approved. Automatic retraining has been queued.",
    }


@router.post("/{dataset_id}/reject")
def reject_dataset(
    dataset_id: int,
    payload: DatasetReviewRequest,
    request: Request,
    admin: Dict[str, Any] = Depends(require_admin),
):
    dataset = get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if dataset.get("status") != "pending":
        raise HTTPException(status_code=400, detail=f"Dataset is already {dataset.get('status')}")

    source = Path(dataset["file_path"])
    destination = source
    if source.is_file():
        destination = REJECTED_DATASETS_DIR / f"dataset-{dataset_id}-{source.name}"
        try:
            shutil.move(str(source), str(destination))
        except OSError:
            logger.exception("Could not move rejected dataset %s", dataset_id)

    rejected = update_dataset(
        dataset_id,
        status="rejected",
        file_path=str(destination),
        reviewed_by=admin.get("id"),
        reviewed_by_name=admin.get("display_name") or admin.get("username") or "",
        reviewed_at=_now(),
        review_notes=(payload.notes or "").strip()[:2000],
    )
    add_audit(
        user_summary(admin),
        "dataset.rejected",
        target_type="dataset",
        target_id=str(dataset_id),
        details={"name": dataset.get("name"), "notes": payload.notes},
        ip=request_ip(request),
    )
    return {"dataset": _public_dataset(rejected), "message": "Dataset rejected. No model changes were made."}


def _now() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
