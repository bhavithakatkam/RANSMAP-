"""
RanSMAP Final Enhancements Test Suite
Verifies three-way dataset splitting, historical dataset preservation,
metric field compatibility, sample catalog channels, and promotion safety.
"""
import inspect
import json
from pathlib import Path
import numpy as np
import pytest

from backend.sample_data import resolve_sample, sample_catalog, SAMPLE_ALIASES
from backend.retraining import three_way_split, _all_approved_samples
import backend.retraining as rt


# ---------------------------------------------------------------------------
# 1 & 2. Three-Way Dataset Splitting & No Overlap
# ---------------------------------------------------------------------------

class TestThreeWaySplitting:
    """Verifies that dataset splitting creates strictly disjoint Train/Val/Test partitions."""

    def test_three_way_split_ratios(self):
        """Splits ~60% train, ~20% val, ~20% test on balanced dataset."""
        # Create balanced binary dataset of 50 samples
        y = np.array([0] * 25 + [1] * 25)
        train_idx, val_idx, test_idx = three_way_split(y, train_size=0.60, val_size=0.20, test_size=0.20)
        
        n = len(y)
        train_ratio = len(train_idx) / n
        val_ratio = len(val_idx) / n
        test_ratio = len(test_idx) / n

        assert 0.55 <= train_ratio <= 0.65, f"Train ratio {train_ratio:.2f} not close to 0.60"
        assert 0.15 <= val_ratio <= 0.25, f"Val ratio {val_ratio:.2f} not close to 0.20"
        assert 0.15 <= test_ratio <= 0.25, f"Test ratio {test_ratio:.2f} not close to 0.20"

    def test_three_way_split_strictly_disjoint(self):
        """Train, validation, and test sets must have ZERO index overlap."""
        y = np.array([0] * 30 + [1] * 30)
        train_idx, val_idx, test_idx = three_way_split(y)

        train_set = set(train_idx)
        val_set = set(val_idx)
        test_set = set(test_idx)

        assert len(train_set & val_set) == 0, "Train and validation partitions overlap!"
        assert len(train_set & test_set) == 0, "Train and test partitions overlap!"
        assert len(val_set & test_set) == 0, "Validation and test partitions overlap!"
        assert train_set | val_set | test_set == set(range(len(y))), "Indices missing from union"

    def test_three_way_split_stratification(self):
        """Both classes must be represented in all three partitions."""
        y = np.array([0] * 20 + [1] * 20)
        train_idx, val_idx, test_idx = three_way_split(y)

        assert len(np.unique(y[train_idx])) == 2, "Train set lacks both classes"
        assert len(np.unique(y[val_idx])) == 2, "Validation set lacks both classes"
        assert len(np.unique(y[test_idx])) == 2, "Independent test set lacks both classes"


# ---------------------------------------------------------------------------
# 3. Independent Test Set Not Used in Fit
# ---------------------------------------------------------------------------

class TestIndependentTestIsolation:
    """Verifies that the independent test set is NEVER passed to model.fit()."""

    def test_independent_test_not_used_in_fit(self):
        source = inspect.getsource(rt)
        # model.fit should only take X_train, y_train and validation_data=(X_val, y_val)
        assert "model.fit(\n            X_train,\n            y_train,\n            validation_data=(X_val, y_val)" in source or \
               "validation_data=(X_val, y_val)" in source, (
            "model.fit must only use X_train and X_val; X_test must be strictly held out"
        )
        # Verify X_test is not passed to fit
        assert "validation_data=(X_test" not in source, "X_test was passed as validation data to fit!"
        assert "model.fit(X_test" not in source, "X_test was passed as training data to fit!"


# ---------------------------------------------------------------------------
# 4, 5, 6, 7. Dataset Accumulation & Exclusion
# ---------------------------------------------------------------------------

class TestDatasetAccumulationAndExclusion:
    """Verifies that historical approved datasets are accumulated while pending/rejected are excluded."""

    def test_all_approved_samples_function_exists(self):
        """The retraining module must implement _all_approved_samples."""
        assert hasattr(rt, "_all_approved_samples"), (
            "_all_approved_samples function missing from backend.retraining"
        )

    def test_historical_dataset_query_filters_approved_only(self):
        """Retraining must explicitly query status='approved'."""
        source = inspect.getsource(rt)
        assert 'status="approved"' in source or "status='approved'" in source, (
            "Retraining must filter database for status='approved' only"
        )

    def test_pending_and_rejected_datasets_excluded(self):
        """Unapproved/pending/rejected datasets must be strictly excluded."""
        source = inspect.getsource(rt)
        assert 'ds.get("status") != "approved"' in source or "status != 'approved'" in source, (
            "Retraining must verify each dataset has status == 'approved' before loading"
        )

    def test_deduplication_tracked(self):
        """Execution paths must be deduplicated across datasets."""
        source = inspect.getsource(rt)
        assert "seen_exec_paths" in source or "canonical" in source, (
            "Retraining must track seen execution paths to prevent duplicate samples"
        )


# ---------------------------------------------------------------------------
# 8. Dashboard Metric Compatibility
# ---------------------------------------------------------------------------

class TestMetricCompatibility:
    """Verifies candidate metadata and metrics dictionary contain unified keys."""

    def test_candidate_meta_contains_test_and_standard_metrics(self):
        source = inspect.getsource(rt)
        for expected_key in [
            "test_accuracy",
            "test_micro_f1",
            "test_ransomware_recall",
            "test_benign_recall",
            "test_fpr",
            "test_fnr",
            "test_confusion_matrix",
            "split_counts",
            "dataset_manifest",
        ]:
            assert expected_key in source, f"Key '{expected_key}' missing from retraining metadata"


# ---------------------------------------------------------------------------
# 9 & 10. Sample Catalog Channel Info & Unavailable Handling
# ---------------------------------------------------------------------------

class TestSampleCatalogChannels:
    """Verifies that the sample catalog returns rich channel availability."""

    def test_catalog_entries_include_channel_details(self):
        catalog = sample_catalog()
        assert len(catalog) > 0
        for entry in catalog:
            assert "channels" in entry, "Catalog entry missing 'channels' map"
            assert "csv_count" in entry, "Catalog entry missing 'csv_count'"
            assert "total_channels" in entry, "Catalog entry missing 'total_channels'"
            assert entry["total_channels"] == 6, "Expected total_channels to be 6"
            assert "is_complete" in entry, "Catalog entry missing 'is_complete'"

    def test_bundled_samples_have_all_six_channels(self):
        catalog = sample_catalog()
        bundled_ids = ["wannacry", "conti", "lockbit", "idle", "firefox", "zip"]
        for entry in catalog:
            if entry["id"] in bundled_ids:
                assert entry["available"] is True, f"Bundled sample {entry['id']} marked unavailable"
                assert entry["csv_count"] == 6, f"Bundled sample {entry['id']} has {entry['csv_count']}/6 channels"
                assert entry["is_complete"] is True, f"Bundled sample {entry['id']} marked not complete"

    def test_unavailable_sample_has_explanation(self):
        catalog = sample_catalog()
        for entry in catalog:
            if not entry["available"]:
                assert entry["note"] is not None, f"Unavailable sample {entry['id']} missing explanatory note"
                assert "missing" in entry["note"].lower() or "not" in entry["note"].lower()


# ---------------------------------------------------------------------------
# 11. Firefox Trace Investigation & Provenance
# ---------------------------------------------------------------------------

class TestFirefoxTraceCharacteristics:
    """Verifies the characteristics of the bundled Firefox trace."""

    def test_firefox_sample_resolves_and_has_traces(self):
        res = resolve_sample("firefox")
        assert res is not None
        assert (res["path"] / "ata_write.csv").is_file()
        assert (res["path"] / "mem_write.csv").is_file()

    def test_firefox_feature_extraction_produces_valid_bounds(self):
        from research.preprocessing import extract_features_sequence
        res = resolve_sample("firefox")
        feats = extract_features_sequence(res["path"])
        assert feats.shape == (300, 23)
        assert np.all(np.isfinite(feats))
        # Storage write entropy (index 4) should be non-negative
        assert np.all(feats[:, 4] >= 0.0)


# ---------------------------------------------------------------------------
# 12. Model Promotion Safety
# ---------------------------------------------------------------------------

class TestPromotionSafety:
    """Verifies promotion logic gates candidate on validation metrics while isolating test set."""

    def test_promotion_gates_on_validation_metrics(self):
        source = inspect.getsource(rt)
        assert "val_f1 >= required_f1" in source, (
            "Promotion must be gated on validation F1 score (candidate selection partition)"
        )
        assert "val_ransomware_recall >= min_ransomware_recall" in source, (
            "Promotion must be gated on validation ransomware recall"
        )

    def test_independent_test_isolated_for_final_reporting(self):
        """Independent test metrics must NOT decide candidate promotion (reporting only)."""
        source = inspect.getsource(rt)
        assert "test_f1 >= required_f1" not in source, (
            "test_f1 should not gate promotion; test partition must be reserved strictly for reporting"
        )
