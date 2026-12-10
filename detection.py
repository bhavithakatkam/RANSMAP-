"""
Detection API Route for RanSMAP
Accepts 6 CSV trace files, extracts paper features, and returns neural network predictions.
"""
import logging
import shutil
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from backend.config import EXPECTED_CSVS, MAX_FILE_SIZE, UPLOAD_DIR
from backend.database import insert_scan
from backend.predictor import get_predictor
from backend.sample_data import resolve_sample
from backend.schemas import DetectionResponse

router = APIRouter(prefix="/api", tags=["Detection"])
logger = logging.getLogger(__name__)


def _save_upload(upload: UploadFile, target: Path) -> int:
    """Streams an upload to disk while enforcing the per-file size cap."""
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


@router.post("/detect", response_model=DetectionResponse)
def detect_trace(
    request: Request,
    files: Optional[List[UploadFile]] = File(None),
    sample_id: Optional[str] = Form(None),
):
    """
    Analyzes an execution trace.
    Either upload the 6 CSV trace files or select a sample_id.
    """
    # Create an isolated temporary folder for this scan
    session_id = str(uuid.uuid4())[:8]
    temp_dir = UPLOAD_DIR / f"scan_{session_id}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        source_name = "Uploaded Trace"
        source_type = "upload"
        if sample_id:
            resolved = resolve_sample(sample_id)
            if not resolved:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"Sample '{sample_id}' is unavailable. Upload trace files instead, "
                        "or mount the full RanSMAP dataset."
                    ),
                )
            scan_dir = resolved["path"]
            source_name = resolved["source_name"]
            source_type = "sample" if resolved["origin"] == "bundled_sample" else "dataset_sample"
        elif files:
            if len(files) == 0:
                raise HTTPException(status_code=400, detail="No files uploaded.")

            # Save uploaded CSVs or extract ZIP archives to temp directory
            saved_stems = set()
            for upload in files:
                fname = Path(upload.filename or "").name.lower()
                if fname.endswith(".zip"):
                    import zipfile
                    zip_target = temp_dir / "_archive.zip"
                    _save_upload(upload, zip_target)
                    try:
                        with zipfile.ZipFile(zip_target, "r") as zf:
                            for member in zf.namelist():
                                mname = Path(member).name.lower()
                                for expected in EXPECTED_CSVS:
                                    if expected in mname:
                                        with zf.open(member) as src, (temp_dir / expected).open("wb") as dst:
                                            shutil.copyfileobj(src, dst)
                                        saved_stems.add(expected)
                                        break
                    finally:
                        zip_target.unlink(missing_ok=True)
                    continue

                for expected in EXPECTED_CSVS:
                    if expected in fname:
                        target = temp_dir / expected
                        _save_upload(upload, target)
                        saved_stems.add(expected)
                        break

            # Check that at least the crucial storage trace is present
            if "ata_write.csv" not in saved_stems:
                raise HTTPException(
                    status_code=400,
                    detail="Missing essential storage trace 'ata_write.csv'. Please upload all 6 RanSMAP CSV files or a ZIP archive containing them.",
                )
            scan_dir = temp_dir
            source_name = f"Uploaded Trace ({len(saved_stems)} files)"
        else:
            raise HTTPException(status_code=400, detail="Must provide either uploaded files or a sample_id.")

        # Load the model only after the request has been validated and the
        # trace files are ready. This keeps startup and invalid requests free
        # of TensorFlow initialization.
        try:
            predictor = get_predictor()
        except Exception as exc:
            logger.exception("Detection model failed to initialize")
            raise HTTPException(
                status_code=503,
                detail="Detection model is unavailable. Check the server logs.",
            ) from exc

        # Run model inference
        result = predictor.predict_execution(scan_dir)

        user = getattr(request.state, "user", None)
        user_id = user.get("id") if user else None

        # Store result in SQLite database
        scan_id = insert_scan(
            source_name=source_name,
            model_id=result["model_id"],
            verdict=result["verdict"],
            probability=result["probability"],
            class_probs=result["class_probs"],
            timeline=result["timeline"],
            summary=result["summary"],
            model_version_id=result.get("model_version_id"),
            user_id=user_id,
            explanation=result.get("explanation"),
            novelty=result.get("novelty"),
            source_type=source_type,
            is_demo=False,
        )

        # Cache extracted input tensors for fast on-demand SHAP explanation
        from backend.predictor import cache_scan_tensors
        if "_feats" in result and "_scaled" in result:
            cache_scan_tensors(scan_id, result["_feats"], result["_scaled"])

        return DetectionResponse(
            scan_id=scan_id,
            model_id=result["model_id"],
            verdict=result["verdict"],
            probability=result["probability"],
            class_probs=result["class_probs"],
            timeline=result["timeline"],
            summary=result["summary"],
            model_version_id=result.get("model_version_id"),
            model_version_label=result.get("model_version_label"),
            explanation=result.get("explanation"),
            novelty=result.get("novelty"),
        )

    finally:
        # Clean up temporary uploaded files
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
