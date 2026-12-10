"""
Tests for RanSMAP Interactive Overall SHAP Summary & Feature Attribution Suite.
Validates on-demand execution, mathematical efficiency axiom, caching,
feature dimension completeness (all 23 features), and zero model modification.
"""
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi import Response

from backend.database import get_scan_by_id, init_db, insert_scan
from backend.predictor import cache_scan_tensors, get_predictor
from backend.sample_data import resolve_sample
from backend.routes.ai_explanation import get_sample_shap_explanation, get_shap_explanation
from research.features import FEATURE_NAMES


@pytest.fixture(scope="module", autouse=True)
def setup_database_and_predictor():
    init_db()
    get_predictor()


class TestShapPerformanceSeparation:
    """Verifies that normal detection remains fast and does not run SHAP automatically."""

    def test_normal_detection_fast_and_does_not_return_shap(self):
        """Normal detection should complete quickly and not compute SHAP."""
        predictor = get_predictor()
        sample = resolve_sample("idle")
        assert sample is not None

        t0 = time.time()
        result = predictor.predict_execution(sample["path"])
        t_detect = time.time() - t0

        assert "verdict" in result
        assert result["verdict"] == "benign"
        assert t_detect < 5.0, f"Detection took {t_detect:.2f}s, expected fast execution"

        # Verify that normal prediction does NOT calculate SHAP
        assert "shap_explanation" not in result

        # Store in database
        scan_id = insert_scan(
            source_name=sample["source_name"],
            model_id=result["model_id"],
            verdict=result["verdict"],
            probability=result["probability"],
            class_probs=result["class_probs"],
            timeline=result["timeline"],
            summary=result["summary"],
            explanation=result.get("explanation"),
            novelty=result.get("novelty"),
            source_type="sample"
        )
        cache_scan_tensors(scan_id, result["_feats"], result["_scaled"])

        scan = get_scan_by_id(scan_id)
        assert scan is not None
        # On-demand SHAP is initially not computed (or empty) until requested
        assert scan.get("shap_explanation") is None


class TestShapEndpointContract:
    """Tests the /api/scans/{scan_id}/shap-explanation endpoint logic."""

    @pytest.fixture(scope="class")
    def wannacry_scan(self):
        predictor = get_predictor()
        sample = resolve_sample("wannacry")
        result = predictor.predict_execution(sample["path"])
        scan_id = insert_scan(
            source_name=sample["source_name"],
            model_id=result["model_id"],
            verdict=result["verdict"],
            probability=result["probability"],
            class_probs=result["class_probs"],
            timeline=result["timeline"],
            summary=result["summary"],
            explanation=result.get("explanation"),
            novelty=result.get("novelty"),
            source_type="sample"
        )
        cache_scan_tensors(scan_id, result["_feats"], result["_scaled"])
        return scan_id

    def test_shap_endpoint_returns_valid_payload(self, wannacry_scan):
        resp_obj = Response()
        data = get_shap_explanation(scan_id=wannacry_scan, response=resp_obj)
        assert data["scan_id"] == wannacry_scan
        assert data["verdict"] == "ransomware"
        assert "base_value" in data
        assert "probability" in data
        assert "delta" in data
        assert "efficiency_check" in data
        assert "method" in data
        assert "top_features" in data
        assert "all_features" in data
        assert "relative_importance" in data
        assert "temporal_distribution" in data
        assert "decision_reasoning" in data

    def test_all_23_features_accounted_for(self, wannacry_scan):
        resp_obj = Response()
        data = get_shap_explanation(scan_id=wannacry_scan, response=resp_obj)
        all_feats = data["all_features"]
        assert len(all_feats) == 23, f"Expected 23 features, found {len(all_feats)}"
        feat_keys = {f["key"] for f in all_feats}
        assert feat_keys == set(FEATURE_NAMES), "Mismatch in feature keys"
        assert len(data["relative_importance"]) == 23

    def test_efficiency_axiom_holds(self, wannacry_scan):
        """Efficiency axiom: Sum of all 23 attributions must equal probability - base_value."""
        resp_obj = Response()
        data = get_shap_explanation(scan_id=wannacry_scan, response=resp_obj)
        delta = data["delta"]
        eff = data["efficiency_check"]
        assert abs(delta - eff) < 1e-3, f"Efficiency violation: delta={delta}, sum(phi)={eff}"
        manual_sum = sum(f["shap_value"] for f in data["all_features"])
        assert abs(manual_sum - eff) < 1e-2, f"Manual sum {manual_sum} does not match {eff}"

    def test_relative_importance_sums_to_100(self, wannacry_scan):
        resp_obj = Response()
        data = get_shap_explanation(scan_id=wannacry_scan, response=resp_obj)
        rel_sum = sum(data["relative_importance"].values())
        assert abs(rel_sum - 100.0) < 1.0, f"Relative importance sum {rel_sum} != 100%"

    def test_positive_and_negative_contributions_partitioned(self, wannacry_scan):
        resp_obj = Response()
        data = get_shap_explanation(scan_id=wannacry_scan, response=resp_obj)
        for pf in data["positive_contributions"]:
            assert pf["shap_value"] >= 0, f"Positive list has negative value {pf['shap_value']}"
            assert pf["direction"] == "positive"
            assert "Increased Ransomware" in pf["direction_label"]
        for nf in data["negative_contributions"]:
            assert nf["shap_value"] < 0, f"Negative list has positive value {nf['shap_value']}"
            assert nf["direction"] == "negative"
            assert "Supported Benign" in nf["direction_label"]

    def test_temporal_distribution_structure(self, wannacry_scan):
        resp_obj = Response()
        data = get_shap_explanation(scan_id=wannacry_scan, response=resp_obj)
        dist = data["temporal_distribution"]
        assert len(dist) > 0
        point = dist[0]
        assert "feature_key" in point
        assert "feature_label" in point
        assert "time_window" in point
        assert "shap_value" in point
        assert "raw_value" in point
        assert "direction" in point

    def test_decision_reasoning_sections(self, wannacry_scan):
        resp_obj = Response()
        data = get_shap_explanation(scan_id=wannacry_scan, response=resp_obj)
        reasoning = data["decision_reasoning"]
        assert len(reasoning["observations"]) > 0
        assert len(reasoning["conflicting_signals"]) > 0
        assert len(reasoning["uncertainty_analysis"]) > 0
        assert len(reasoning["cybersecurity_context"]) > 0
        assert len(reasoning["examiner_notes"]) > 0


class TestShapCaching:
    """Verifies server-side and database caching."""

    def test_subsequent_request_is_cached(self):
        predictor = get_predictor()
        sample = resolve_sample("conti")
        result = predictor.predict_execution(sample["path"])
        scan_id = insert_scan(
            source_name=sample["source_name"],
            model_id=result["model_id"],
            verdict=result["verdict"],
            probability=result["probability"],
            class_probs=result["class_probs"],
            timeline=result["timeline"],
            summary=result["summary"],
            explanation=result.get("explanation"),
            novelty=result.get("novelty"),
            source_type="sample"
        )
        cache_scan_tensors(scan_id, result["_feats"], result["_scaled"])

        # First SHAP call computes
        resp_obj = Response()
        t0 = time.time()
        d1 = get_shap_explanation(scan_id=scan_id, response=resp_obj, refresh=True)
        t_first = time.time() - t0
        assert d1["cached"] is False

        # Second SHAP call uses cache and returns instantly
        t0 = time.time()
        d2 = get_shap_explanation(scan_id=scan_id, response=resp_obj, refresh=False)
        t_second = time.time() - t0
        assert d2["cached"] is True
        assert t_second < 0.1, f"Cache retrieval took {t_second:.3f}s, expected < 0.1s"
        assert d1["delta"] == d2["delta"]

        # Verify persisted in database
        scan = get_scan_by_id(scan_id)
        assert scan["shap_explanation"] is not None


class TestShapSampleDirectEndpoint:
    """Tests direct on-demand SHAP endpoint for samples."""

    def test_direct_sample_shap_wannacry(self):
        resp_obj = Response()
        data = get_sample_shap_explanation(sample_id="wannacry", response=resp_obj)
        assert data["verdict"] == "ransomware"
        assert len(data["all_features"]) == 23

    def test_direct_sample_shap_zip(self):
        resp_obj = Response()
        data = get_sample_shap_explanation(sample_id="zip", response=resp_obj)
        assert data["verdict"] == "benign"
        assert data["probability"] < 0.50
        assert len(data["all_features"]) == 23

    def test_invalid_scan_raises_404(self):
        from fastapi import HTTPException
        resp_obj = Response()
        with pytest.raises(HTTPException) as exc_info:
            get_shap_explanation(scan_id=9999999, response=resp_obj)
        assert exc_info.value.status_code == 404

    def test_invalid_sample_raises_404(self):
        from fastapi import HTTPException
        resp_obj = Response()
        with pytest.raises(HTTPException) as exc_info:
            get_sample_shap_explanation(sample_id="non_existent_sample_xyz", response=resp_obj)
        assert exc_info.value.status_code == 404


class TestModelSafetyAndInvariance:
    """Verifies that running SHAP never modifies model weights or changes active model."""

    def test_active_model_remains_v1_baseline(self):
        predictor = get_predictor()
        assert predictor.version_label == "v1-baseline" or predictor.model_dir.name == "baseline_binary"

    def test_weights_file_checksum_unaltered(self):
        import hashlib
        weights_path = PROJECT_ROOT / "saved_models" / "baseline_binary" / "model.weights.h5"
        assert weights_path.exists()
        current_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        assert current_sha.startswith("2b84a056"), f"Model weights altered! Current sha: {current_sha}"


class TestFastAPIJsonSerialization:
    """Verifies that the SHAP explanation payload serializes cleanly through FastAPI's jsonable_encoder."""

    def test_shap_payload_serializes_via_jsonable_encoder(self):
        from fastapi.encoders import jsonable_encoder
        resp_obj = Response()
        data = get_sample_shap_explanation(sample_id="wannacry", response=resp_obj)
        encoded = jsonable_encoder(data)
        assert isinstance(encoded, dict)
        assert "temporal_distribution" in encoded
        assert len(encoded["temporal_distribution"]) > 0
        for pt in encoded["temporal_distribution"]:
            assert isinstance(pt["shap_value"], (float, int))
            assert isinstance(pt["raw_value"], (float, int))
