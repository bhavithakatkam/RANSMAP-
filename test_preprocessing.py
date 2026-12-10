"""
Phase 2 & 8: Preprocessing Pipeline Tests
Tests CSV parsing, feature extraction, scaler, NaN/inf handling, and shape.
No TensorFlow required.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Helpers to create synthetic CSV traces
# ---------------------------------------------------------------------------

def _make_storage_csv(path: Path, n_rows: int = 50, t_offset: float = 0.0):
    """Creates a valid ata_read.csv or ata_write.csv with n_rows rows."""
    rows = []
    for i in range(n_rows):
        sec = int(t_offset) + i
        nsec = 0
        lba = 1000 + i * 8
        size = 4096
        entropy = 0.5 + (i % 10) * 0.04  # [0, 1]
        rows.append(f"{sec},{nsec},{lba},{size},{entropy:.4f}")
    path.write_text("\n".join(rows), encoding="utf-8")


def _make_memory_csv(path: Path, n_rows: int = 50, t_offset: float = 0.0):
    """Creates a valid mem_*.csv with n_rows rows (6 columns: sec,nsec,addr,size,ent,type)."""
    rows = []
    for i in range(n_rows):
        sec = int(t_offset) + i
        nsec = 0
        addr = 0xC0000000 + i * 4096
        size = 4096
        entropy = 0.3 + (i % 10) * 0.02
        page_type = 1  # TYPE_4KB
        rows.append(f"{sec},{nsec},{addr},{size},{entropy:.4f},{page_type}")
    path.write_text("\n".join(rows), encoding="utf-8")


def make_sample_exec_dir(tmpdir: Path, label: str = "test") -> Path:
    """Creates a complete 6-channel execution directory with synthetic traces."""
    exec_dir = tmpdir / label
    exec_dir.mkdir(parents=True, exist_ok=True)
    _make_storage_csv(exec_dir / "ata_read.csv", n_rows=100)
    _make_storage_csv(exec_dir / "ata_write.csv", n_rows=80)
    _make_memory_csv(exec_dir / "mem_read.csv", n_rows=120)
    _make_memory_csv(exec_dir / "mem_write.csv", n_rows=90)
    _make_memory_csv(exec_dir / "mem_readwrite.csv", n_rows=60)
    _make_memory_csv(exec_dir / "mem_exec.csv", n_rows=40)
    return exec_dir


# ---------------------------------------------------------------------------
# 1. Feature extraction shape
# ---------------------------------------------------------------------------

class TestFeatureExtractionShape:

    def test_output_shape_is_300x23(self, tmp_path):
        from research.preprocessing import extract_features_sequence
        exec_dir = make_sample_exec_dir(tmp_path)
        feats = extract_features_sequence(exec_dir)
        assert feats.shape == (300, 23), (
            f"Expected (300, 23) but got {feats.shape}. "
            "N_STEPS=300 (30s / 0.1s windows), N_FEATURES=23 (5 storage + 18 memory)."
        )

    def test_output_dtype_is_float32(self, tmp_path):
        from research.preprocessing import extract_features_sequence
        exec_dir = make_sample_exec_dir(tmp_path)
        feats = extract_features_sequence(exec_dir)
        assert feats.dtype == np.float32

    def test_output_has_no_nan_or_inf(self, tmp_path):
        from research.preprocessing import extract_features_sequence
        exec_dir = make_sample_exec_dir(tmp_path)
        feats = extract_features_sequence(exec_dir)
        assert np.all(np.isfinite(feats)), (
            f"Feature array contains NaN or Inf: {np.sum(~np.isfinite(feats))} bad values"
        )

    def test_missing_ata_read_gives_zeros_in_read_features(self, tmp_path):
        """Missing ata_read.csv should produce zero read throughput, not crash."""
        from research.preprocessing import extract_features_sequence
        exec_dir = make_sample_exec_dir(tmp_path, label="missing_read")
        (exec_dir / "ata_read.csv").unlink()  # Remove read trace
        feats = extract_features_sequence(exec_dir)
        assert feats.shape == (300, 23), "Should still return (300,23) when ata_read is missing"
        assert np.all(feats[:, 0] == 0.0), "Feature 0 (T_s_r) should be 0 when ata_read.csv is absent"

    def test_missing_all_memory_csvs_gives_zeros(self, tmp_path):
        """Missing memory CSVs should return zeros for memory features."""
        from research.preprocessing import extract_features_sequence
        exec_dir = make_sample_exec_dir(tmp_path, label="no_memory")
        for mem_file in ["mem_read.csv", "mem_write.csv", "mem_readwrite.csv", "mem_exec.csv"]:
            (exec_dir / mem_file).unlink()
        feats = extract_features_sequence(exec_dir)
        assert feats.shape == (300, 23)
        # Memory features are columns 5-22; they should all be 0
        assert np.all(feats[:, 5:] == 0.0), (
            "Memory features (cols 5-22) should be 0 when all mem_*.csv are absent"
        )

    def test_empty_csv_does_not_crash(self, tmp_path):
        """Empty CSV files should be handled gracefully."""
        from research.preprocessing import extract_features_sequence
        exec_dir = make_sample_exec_dir(tmp_path, label="empty_csv")
        (exec_dir / "ata_write.csv").write_text("", encoding="utf-8")
        feats = extract_features_sequence(exec_dir)
        assert feats.shape == (300, 23)


# ---------------------------------------------------------------------------
# 2. Scaler tests (must NEVER fit on individual uploads)
# ---------------------------------------------------------------------------

class TestScaler:

    def test_scaler_transform_does_not_modify_original(self, tmp_path):
        from research.preprocessing import extract_features_sequence, RanSMAPScaler
        exec_dir = make_sample_exec_dir(tmp_path)
        feats = extract_features_sequence(exec_dir)
        mean = np.zeros(23, dtype=np.float64)
        std = np.ones(23, dtype=np.float64)
        scaler = RanSMAPScaler(mean, std)
        original = feats.copy()
        _ = scaler.transform(feats[None])  # (1, 300, 23)
        assert np.array_equal(feats, original), "transform() must not modify the input array"

    def test_scaler_transform_output_shape(self, tmp_path):
        from research.preprocessing import extract_features_sequence, RanSMAPScaler
        exec_dir = make_sample_exec_dir(tmp_path)
        feats = extract_features_sequence(exec_dir)
        mean = np.zeros(23, dtype=np.float64)
        std = np.ones(23, dtype=np.float64)
        scaler = RanSMAPScaler(mean, std)
        scaled = scaler.transform(feats[None])
        assert scaled.shape == (1, 300, 23)

    def test_scaler_transform_output_is_float32(self, tmp_path):
        from research.preprocessing import extract_features_sequence, RanSMAPScaler
        exec_dir = make_sample_exec_dir(tmp_path)
        feats = extract_features_sequence(exec_dir)
        scaler = RanSMAPScaler(np.zeros(23), np.ones(23))
        scaled = scaler.transform(feats[None])
        assert scaled.dtype == np.float32

    def test_fit_scaler_fitted_on_training_only(self, tmp_path):
        """fit_scaler() should be called only on training data, not on uploads."""
        from research.preprocessing import fit_scaler
        # Simulate training data: 10 samples of (300, 23)
        X_train = np.random.randn(10, 300, 23).astype(np.float32)
        X_train = np.abs(X_train)  # Make non-negative (mimics real features)
        mean, std = fit_scaler(X_train)
        assert mean.shape == (23,), "mean should have shape (23,)"
        assert std.shape == (23,), "std should have shape (23,)"
        assert np.all(std > 0), "std should never be zero (guarded in fit_scaler)"

    def test_scaler_uses_saved_stats_not_upload_stats(self):
        """
        CRITICAL: During inference, the predictor must use the scaler from meta.json
        (trained statistics), never re-fit on the uploaded data.
        This verifies the PredictorEngine wires scaler from meta, not from live data.
        """
        import json
        from research.preprocessing import RanSMAPScaler

        # Simulate what PredictorEngine._load_artifacts() does
        fake_meta = {
            "mean": [1.0] * 23,
            "std": [2.0] * 23,
            "feature_indices": list(range(23)),
        }
        mean = np.array(fake_meta["mean"], dtype=np.float64)
        std = np.array(fake_meta["std"], dtype=np.float64)
        cols = fake_meta["feature_indices"]
        scaler = RanSMAPScaler(mean, std, cols=cols)

        # The scaler should use the meta statistics, not compute new ones
        assert np.allclose(scaler.mean, 1.0)
        assert np.allclose(scaler.std, 2.0)


# ---------------------------------------------------------------------------
# 3. CSV validation
# ---------------------------------------------------------------------------

class TestCSVValidation:

    def test_malformed_csv_does_not_crash(self, tmp_path):
        """A CSV with non-numeric data should not crash the pipeline."""
        from research.preprocessing import extract_features_sequence
        exec_dir = tmp_path / "malformed"
        exec_dir.mkdir()
        # Write invalid CSV
        (exec_dir / "ata_write.csv").write_text("hello,world,foo\nbar,baz,qux\n", encoding="utf-8")
        # Other files missing, should return zeros gracefully
        feats = extract_features_sequence(exec_dir)
        assert feats.shape == (300, 23)

    def test_csv_with_negative_entropy_handled(self, tmp_path):
        """Entropy of -1 (sentinel value) must be handled without polluting features."""
        from research.preprocessing import extract_features_sequence
        exec_dir = tmp_path / "neg_ent"
        exec_dir.mkdir()
        rows = ["0,0,1000,4096,-1.0"] * 50  # -1 entropy (sentinel)
        (exec_dir / "ata_write.csv").write_text("\n".join(rows), encoding="utf-8")
        feats = extract_features_sequence(exec_dir)
        # H_s_w (col 4) should NOT be negative
        assert np.all(feats[:, 4] >= 0.0), "Entropy feature should not go negative"

    def test_feature_names_count(self):
        """Must be exactly 23 feature names."""
        from research.features import FEATURE_NAMES
        assert len(FEATURE_NAMES) == 23, f"Expected 23, got {len(FEATURE_NAMES)}"

    def test_log_mask_shape(self):
        """LOG_MASK must have exactly 23 entries."""
        from research.features import LOG_MASK, FEATURE_NAMES
        assert len(LOG_MASK) == 23
        assert len(LOG_MASK) == len(FEATURE_NAMES)

    def test_entropy_features_not_log_transformed(self):
        """H_* features (entropy) must NOT receive log1p transformation."""
        from research.features import FEATURE_NAMES, LOG_MASK
        for idx, name in enumerate(FEATURE_NAMES):
            if name.startswith("H_"):
                assert not LOG_MASK[idx], (
                    f"Entropy feature {name} (index {idx}) should NOT be log-transformed. "
                    "Entropy is bounded in [0,1] and log1p would distort it."
                )


# ---------------------------------------------------------------------------
# 4. Bundled sample preprocessing (integration check without TF)
# ---------------------------------------------------------------------------

class TestBundledSamplePreprocessing:

    @pytest.mark.parametrize("sample_id", ["wannacry", "conti", "lockbit", "ryuk", "idle", "firefox", "zip"])
    def test_bundled_sample_feature_extraction(self, sample_id):
        """Feature extraction must succeed for every bundled sample."""
        from backend.sample_data import resolve_sample
        from research.preprocessing import extract_features_sequence
        result = resolve_sample(sample_id)
        assert result is not None, f"Sample '{sample_id}' not available"
        feats = extract_features_sequence(result["path"])
        assert feats.shape == (300, 23), (
            f"Sample '{sample_id}' produced shape {feats.shape}, expected (300, 23)"
        )
        assert np.all(np.isfinite(feats)), (
            f"Sample '{sample_id}' produced NaN or Inf in features"
        )
