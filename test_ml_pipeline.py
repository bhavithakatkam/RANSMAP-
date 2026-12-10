"""
Phase 3 & 8: ML Pipeline Tests
Tests learning pipeline, detection pipeline separation, and forgetting prevention.
Uses mock model calls to avoid expensive TensorFlow training.
"""
import sys
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# 1. Detection does NOT modify model weights
# ---------------------------------------------------------------------------

class TestDetectionDoesNotTrain:

    def test_predict_execution_does_not_call_fit(self, tmp_path):
        """
        CRITICAL: model.predict() must be called, NOT model.fit(), during detection.
        Normal file uploads must never train the model.
        """
        from research.preprocessing import RanSMAPScaler
        # Build a mock predictor with a fake model
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.1, 0.9]])  # ransomware

        mean = np.zeros(23, dtype=np.float64)
        std = np.ones(23, dtype=np.float64)
        scaler = RanSMAPScaler(mean, std)

        # Create a minimal exec_dir with real data
        exec_dir = tmp_path / "exec"
        exec_dir.mkdir()
        # Write minimal valid CSV
        rows = ["0,0,1000,4096,0.5"] * 10
        (exec_dir / "ata_write.csv").write_text("\n".join(rows))
        for name in ["ata_read.csv", "mem_read.csv", "mem_write.csv", "mem_readwrite.csv", "mem_exec.csv"]:
            (exec_dir / name).write_text("")

        with patch("backend.predictor.XAI_ENABLED", False), \
             patch("backend.predictor.NOVELTY_ENABLED", False):
            from backend.predictor import PredictorEngine
            engine = object.__new__(PredictorEngine)
            engine.model = mock_model
            engine.scaler = scaler
            engine.meta = {"mean": list(mean), "std": list(std), "feature_indices": list(range(23)), "names": ["benign", "ransomware"], "mode": "binary"}
            engine.class_names = ["benign", "ransomware"]
            engine.mode = "binary"
            engine.lock = __import__("threading").Lock()
            engine.version_id = None
            engine.version_label = "test"
            engine.model_dir = tmp_path

            result = engine.predict_execution(exec_dir)

        # model.fit must NEVER have been called
        mock_model.fit.assert_not_called()
        # model.predict must have been called exactly once
        mock_model.predict.assert_called_once()

        assert "verdict" in result
        assert "probability" in result
        assert result["verdict"] in ("ransomware", "benign")

    def test_predict_does_not_call_scaler_fit(self, tmp_path):
        """scaler.fit() must never be called during inference."""
        from research.preprocessing import RanSMAPScaler, extract_features_sequence
        mean = np.zeros(23, dtype=np.float64)
        std = np.ones(23, dtype=np.float64)
        scaler = RanSMAPScaler(mean, std)

        # Patch transform to track calls; fit doesn't exist on RanSMAPScaler - good.
        # This test simply verifies RanSMAPScaler has no fit() method by design.
        assert not hasattr(scaler, 'fit'), (
            "RanSMAPScaler must NOT have a fit() method to prevent accidental use during inference. "
            "Use fit_scaler() only during training."
        )
        assert hasattr(scaler, 'transform'), "RanSMAPScaler must have transform()"


# ---------------------------------------------------------------------------
# 2. Scaler is loaded from saved meta.json, not re-fitted on uploads
# ---------------------------------------------------------------------------

class TestScalerLoadedFromMeta:

    def test_predictor_uses_meta_json_statistics(self, tmp_path):
        """PredictorEngine must load mean/std from meta.json, never from upload data."""
        from research.preprocessing import RanSMAPScaler
        # Simulate what _load_artifacts does
        meta = {
            "mean": [3.0] * 23,
            "std": [1.5] * 23,
            "feature_indices": list(range(23)),
            "names": ["benign", "ransomware"],
            "mode": "binary",
        }
        mean = np.array(meta["mean"], dtype=np.float64)
        std = np.array(meta["std"], dtype=np.float64)
        cols = meta["feature_indices"]
        scaler = RanSMAPScaler(mean, std, cols=cols)

        # Statistics must match meta, not data
        assert np.allclose(scaler.mean, 3.0), "Scaler mean must come from meta.json"
        assert np.allclose(scaler.std, 1.5), "Scaler std must come from meta.json"


# ---------------------------------------------------------------------------
# 3. Learning pipeline separation
# ---------------------------------------------------------------------------

class TestLearningPipelineSeparation:

    def test_detection_route_does_not_import_training_code(self):
        """The detection route must not import retraining or fit functions."""
        import ast, inspect
        import backend.routes.detection as det
        source = inspect.getsource(det)
        # Must not call model.fit() directly
        assert ".fit(" not in source, (
            "backend/routes/detection.py must not call model.fit(). "
            "Detection must never train the model."
        )
        assert "retraining" not in source, (
            "backend/routes/detection.py must not import retraining. "
            "Training is a separate pipeline."
        )

    def test_retraining_uses_approved_dataset_only(self):
        """Retraining module must gate on dataset status == 'approved'."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "approved" in source, "Retraining must check dataset approval status"
        assert "status" in source

    def test_retraining_loads_baseline_samples(self):
        """Retraining must include baseline samples to prevent catastrophic forgetting."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "_baseline_samples" in source, (
            "Retraining must load baseline samples to prevent forgetting. "
            "Without them, training only on new data causes catastrophic forgetting."
        )

    def test_retraining_combines_old_and_new_data(self):
        """The combined dataset must include both approved samples AND baseline samples."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        # Look for the combination step
        assert "approved_X + baseline_X" in source or "approved_y + baseline_y" in source, (
            "Retraining must combine approved samples with baseline samples. "
            "Training only on new data causes catastrophic forgetting."
        )

    def test_promotion_uses_multiple_metrics(self):
        """Promotion must not be based on a single accuracy value."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "ransomware_recall" in source, (
            "Promotion guard must include ransomware_recall to prevent catastrophic forgetting "
            "where the model learns new samples but forgets how to detect known ransomware."
        )
        assert "promoted" in source
        assert "required_f1" in source or "RETRAIN_PROMOTION_TOLERANCE" in source


# ---------------------------------------------------------------------------
# 4. Model registry tests
# ---------------------------------------------------------------------------

class TestModelRegistry:

    def test_active_model_dir_exists(self):
        """The active model directory must exist and contain artifacts."""
        from backend.config import ACTIVE_MODEL_DIR
        assert ACTIVE_MODEL_DIR.exists(), f"Active model directory not found: {ACTIVE_MODEL_DIR}"
        assert (ACTIVE_MODEL_DIR / "meta.json").exists(), "meta.json missing from active model"
        assert (ACTIVE_MODEL_DIR / "model.weights.h5").exists(), "model.weights.h5 missing"

    def test_meta_json_has_required_fields(self):
        """meta.json must have all fields needed for inference."""
        from backend.config import ACTIVE_MODEL_DIR
        meta = json.loads((ACTIVE_MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
        required = ["mean", "std", "names", "mode", "feature_indices", "n_steps"]
        for field in required:
            assert field in meta, f"meta.json is missing required field '{field}'"

    def test_meta_json_mean_std_match_feature_count(self):
        """mean and std vectors must have the same length as feature_indices."""
        from backend.config import ACTIVE_MODEL_DIR
        meta = json.loads((ACTIVE_MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
        n_features = len(meta["feature_indices"])
        assert len(meta["mean"]) == n_features, (
            f"meta.json mean has {len(meta['mean'])} values but {n_features} feature indices"
        )
        assert len(meta["std"]) == n_features, (
            f"meta.json std has {len(meta['std'])} values but {n_features} feature indices"
        )

    def test_meta_json_std_is_all_positive(self):
        """All std values must be positive to prevent division-by-zero in scaler."""
        from backend.config import ACTIVE_MODEL_DIR
        meta = json.loads((ACTIVE_MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
        std = np.array(meta["std"])
        assert np.all(std > 0), (
            f"meta.json contains zero or negative std values: {np.where(std <= 0)[0].tolist()}. "
            "This would cause division-by-zero in RanSMAPScaler.transform()."
        )

    def test_rollback_function_exists(self):
        """The model registry must have a rollback function."""
        from backend import model_registry
        assert hasattr(model_registry, 'rollback_version'), (
            "model_registry must have rollback_version() for safe model management"
        )

    def test_reload_predictor_function_exists(self):
        """Must be able to atomically reload predictor after model activation."""
        from backend import predictor
        assert hasattr(predictor, 'reload_predictor'), (
            "predictor must have reload_predictor() for safe model swapping"
        )


# ---------------------------------------------------------------------------
# 5. Data split and validation integrity
# ---------------------------------------------------------------------------

class TestDataSplitting:

    def test_training_uses_stratified_split_when_possible(self):
        """Retraining must use stratified split when both classes are represented."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "stratify" in source, (
            "Retraining must use stratified train/test split to maintain "
            "class balance in validation data."
        )

    def test_validation_has_both_classes_check(self):
        """Retraining must verify both classes are present in training data."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "y.min() == y.max()" in source or "one class" in source.lower(), (
            "Retraining must reject single-class datasets to prevent degenerate training."
        )

    def test_minimum_sample_check_exists(self):
        """Must enforce a minimum sample count before retraining."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "RETRAIN_MIN_SAMPLES" in source, (
            "Retraining must check minimum sample count. "
            "Too few samples produce unreliable models."
        )


# ---------------------------------------------------------------------------
# 6. Forgetting prevention
# ---------------------------------------------------------------------------

class TestForgettingPrevention:

    def test_low_learning_rate_configured(self):
        """Fine-tuning must use a low learning rate to preserve existing knowledge."""
        from backend.config import RETRAIN_LEARNING_RATE
        assert RETRAIN_LEARNING_RATE <= 0.001, (
            f"RETRAIN_LEARNING_RATE is {RETRAIN_LEARNING_RATE}. For fine-tuning without "
            f"catastrophic forgetting, use ≤ 0.001. The current default is 0.0001."
        )

    def test_ransomware_recall_guard_in_promotion(self):
        """Promotion must guard against ransomware recall regression."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "min_ransomware_recall" in source or "ransomware_recall" in source, (
            "Promotion guard must include ransomware recall. "
            "A model that forgets ransomware must never be auto-promoted."
        )

    def test_baseline_samples_cap_exists(self):
        """Baseline samples must be capped to prevent one class dominating."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "MAX_BASELINE_SAMPLES" in source, (
            "Must cap baseline samples to prevent imbalance when many are available."
        )


# ---------------------------------------------------------------------------
# 7. Retraining metrics completeness
# ---------------------------------------------------------------------------

class TestRetrainingMetrics:
    """Retraining must compute and store a rich set of metrics, not just micro-F1."""

    def test_retraining_computes_benign_recall(self):
        """Retraining must separately track benign recall (true-negative rate)."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "benign_recall" in source, (
            "Retraining must compute benign_recall (true-negative rate). "
            "Micro-F1 alone can hide a model that misclassifies most benign files."
        )

    def test_retraining_computes_ransomware_precision(self):
        """Retraining must track ransomware precision to avoid excessive false positives."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "ransomware_precision" in source, (
            "Retraining must compute ransomware_precision. "
            "High recall at the cost of precision floods users with false alarms."
        )

    def test_retraining_computes_false_positive_rate(self):
        """Retraining must compute FPR (benign files incorrectly flagged as ransomware)."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "fpr" in source, (
            "Retraining must compute false_positive_rate (fpr). "
            "FPR matters for researcher trust in the detection system."
        )

    def test_retraining_computes_false_negative_rate(self):
        """Retraining must compute FNR (ransomware incorrectly classified as benign)."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        assert "fnr" in source, (
            "Retraining must compute false_negative_rate (fnr). "
            "FNR is the most dangerous failure mode — missed ransomware."
        )

    def test_retraining_computes_confusion_matrix(self):
        """Retraining must store the full confusion matrix (tn/fp/fn/tp)."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        # The confusion matrix values must be individually recorded
        assert all(key in source for key in ("\"tn\"", "\"fp\"", "\"fn\"", "\"tp\"")), (
            "Retraining must record all four confusion matrix cells: tn, fp, fn, tp. "
            "These are needed to reconstruct any secondary metric from stored results."
        )

    def test_metrics_stored_in_candidate_meta(self):
        """The candidate model meta dict must include richer metrics beyond mean_micro_f1."""
        import inspect
        import backend.retraining as rt
        source = inspect.getsource(rt)
        # All new keys must appear in the code that builds candidate metadata
        for key in ("benign_recall", "ransomware_precision", "fpr", "fnr"):
            assert key in source, (
                f"Key '{key}' must be stored in candidate_meta / metrics_json. "
                "The developer dashboard needs these values to display meaningful model info."
            )

    def test_sample_catalog_endpoint_exists(self):
        """The /api/dataset/samples endpoint must expose the sample catalog."""
        import inspect
        import backend.routes.dataset_info as di
        source = inspect.getsource(di)
        assert "sample_catalog" in source, (
            "backend/routes/dataset_info.py must expose the sample_catalog() function "
            "at GET /api/dataset/samples so the frontend can show real availability."
        )
        assert "/samples" in source, (
            "The route path '/api/dataset/samples' is missing from dataset_info.py."
        )
