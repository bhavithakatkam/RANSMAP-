"""
AI explanation API route for RanSMAP.

Kept separate from the detection route so the CNN-LSTM/XAI response is returned
immediately. The browser calls this endpoint afterward and shows a loading state
while the narrative is generated.
"""
import logging
from typing import Any, Dict, Optional
import numpy as np
from fastapi import APIRouter, HTTPException, Response

from backend.database import get_scan_by_id, save_scan_shap_explanation
from backend.llm_explainer import generate_llm_explanation
from backend.predictor import get_cached_scan_tensors, get_predictor
from backend.sample_data import resolve_sample
from backend.schemas import LLMExplanationResponse
from research.preprocessing import extract_features_sequence

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/scans", tags=["AI Explanation"])


def sanitize_json_payload(obj: Any) -> Any:
    """Recursively converts NumPy scalars and verifies finite numbers for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_payload(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_json_payload(v) for v in obj]
    elif isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite floating-point value encountered in SHAP payload: {val}")
        return val
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return sanitize_json_payload(obj.tolist())
    return obj


@router.get("/{scan_id}/analyst-explanation", response_model=LLMExplanationResponse)
@router.get("/{scan_id}/llm-explanation", response_model=LLMExplanationResponse, include_in_schema=False)
def explain_scan(scan_id: int, response: Response, refresh: bool = False):
    """Returns external AI when available, otherwise the built-in XAI analyst."""
    response.headers["Cache-Control"] = "no-store"
    scan = get_scan_by_id(scan_id)
    if not scan:
        raise HTTPException(status_code=404, detail=f"Scan ID {scan_id} not found.")
    try:
        return generate_llm_explanation(scan, refresh=refresh)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{scan_id}/shap-explanation")
@router.post("/{scan_id}/shap-explanation")
def get_shap_explanation(scan_id: int, response: Response, refresh: bool = False):
    """
    On-Demand SHAP Explainability Endpoint.
    Computes authentic KernelSHAP feature attributions across the 23 paper features
    using the existing trained 1D-CNN + LSTM neural network and actual input trace.
    Returns cached result when already generated.
    """
    response.headers["Cache-Control"] = "no-store"
    scan = get_scan_by_id(scan_id)
    if not scan:
        raise HTTPException(status_code=404, detail=f"Scan ID {scan_id} not found.")

    # 1. Return cached database result if available and refresh is not forced
    if not refresh and scan.get("shap_explanation"):
        cached_data = dict(scan["shap_explanation"])
        cached_data["cached"] = True
        return sanitize_json_payload(cached_data)

    # 2. Retrieve scaled and raw feature tensors
    tensors = get_cached_scan_tensors(scan_id)
    predictor = get_predictor()

    scaled = None
    raw_feats = None

    if tensors:
        scaled = tensors.get("scaled")
        raw_feats = tensors.get("feats")

    # If not in memory cache, attempt to resolve via sample catalog if this was a known sample
    if scaled is None or raw_feats is None:
        source_name = str(scan.get("source_name", "")).lower()
        matched_sample = None
        for sample_key in ["wannacry", "conti", "lockbit", "ryuk", "idle", "firefox", "zip"]:
            if sample_key in source_name:
                matched_sample = sample_key
                break

        if matched_sample:
            resolved = resolve_sample(matched_sample)
            if resolved and resolved["path"].is_dir():
                try:
                    raw_feats = extract_features_sequence(resolved["path"])
                    scaled = predictor.scaler.transform(raw_feats[None])
                except Exception as exc:
                    logger.warning("Failed to regenerate sample tensors: %s", exc)

    if scaled is None or raw_feats is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Feature tensors for scan #{scan_id} are no longer in active memory cache "
                "and source trace cannot be regenerated. Please rerun the scan to inspect SHAP attributions."
            ),
        )

    # 3. Compute authentic KernelSHAP attributions
    try:
        shap_result = predictor.explain_with_shap(scaled, raw_feats)
        shap_result["scan_id"] = scan_id
        shap_result["model_id"] = scan.get("model_id") or predictor.version_label or "v1-baseline"
        shap_result["cached"] = False

        # Save to database cache
        clean_result = sanitize_json_payload(shap_result)
        save_scan_shap_explanation(scan_id, clean_result)
        return clean_result
    except Exception as exc:
        logger.exception("SHAP attribution computation failed for scan %s", scan_id)
        raise HTTPException(
            status_code=500,
            detail=f"SHAP explanation calculation failed: {str(exc)}",
        ) from exc


@router.get("/sample/{sample_id}/shap-explanation")
@router.post("/sample/{sample_id}/shap-explanation")
def get_sample_shap_explanation(sample_id: str, response: Response):
    """Directly evaluates KernelSHAP attributions for a bundled or catalog sample."""
    response.headers["Cache-Control"] = "no-store"
    resolved = resolve_sample(sample_id)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    predictor = get_predictor()
    try:
        raw_feats = extract_features_sequence(resolved["path"])
        scaled = predictor.scaler.transform(raw_feats[None])
        shap_result = predictor.explain_with_shap(scaled, raw_feats)
        shap_result["scan_id"] = 0
        shap_result["sample_id"] = sample_id
        shap_result["source_name"] = resolved.get("source_name", sample_id)
        shap_result["model_id"] = predictor.version_label or "v1-baseline"
        shap_result["cached"] = False
        return sanitize_json_payload(shap_result)
    except Exception as exc:
        logger.exception("Sample SHAP calculation failed for %s", sample_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
