"""
Phase 4: Frontend Sample Button Tests
Tests all six sample IDs, their availability, and correct backend behaviour.
No TensorFlow required - mock model calls where needed.
"""
import sys
import os
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest


# ---------------------------------------------------------------------------
# 1. Sample catalog availability
# ---------------------------------------------------------------------------

class TestSampleButtonIds:
    """Verify that the six frontend sample IDs are known and correctly wired."""

    FRONTEND_SAMPLE_IDS = ["wannacry", "conti", "lockbit", "idle", "firefox", "zip"]

    def test_all_frontend_sample_ids_are_in_alias_map(self):
        """Every sample ID shown in index.html must be a known alias."""
        from backend.sample_data import SAMPLE_ALIASES
        for sid in self.FRONTEND_SAMPLE_IDS:
            assert sid in SAMPLE_ALIASES, (
                f"Sample ID '{sid}' used in frontend is not in SAMPLE_ALIASES. "
                f"Known IDs: {list(SAMPLE_ALIASES.keys())}"
            )

    def test_zip_button_present_in_html(self):
        """The original zip button must be present in index.html."""
        html_path = PROJECT_ROOT / "frontend" / "index.html"
        assert html_path.exists(), "frontend/index.html not found"
        content = html_path.read_text(encoding="utf-8")
        assert 'data-sample="zip"' in content, (
            "frontend/index.html is missing data-sample=\"zip\". "
            "The Zip Compression button should be present."
        )

    def test_six_sample_buttons_present(self):
        """Exactly six sample buttons must be in the HTML."""
        html_path = PROJECT_ROOT / "frontend" / "index.html"
        content = html_path.read_text(encoding="utf-8")
        import re
        buttons = re.findall(r'data-sample="(\w+)"', content)
        assert len(buttons) == 6, (
            f"Expected 6 sample buttons, found {len(buttons)}: {buttons}"
        )

    def test_wannacry_sample_resolves(self):
        from backend.sample_data import resolve_sample
        result = resolve_sample("wannacry")
        assert result is not None, "wannacry sample could not be resolved"
        assert result["expected_verdict"] == "ransomware"
        assert result["path"].is_dir()
        assert (result["path"] / "ata_write.csv").exists()

    def test_conti_sample_resolves(self):
        from backend.sample_data import resolve_sample
        result = resolve_sample("conti")
        assert result is not None, "conti sample could not be resolved"
        assert result["expected_verdict"] == "ransomware"
        assert result["path"].is_dir()

    def test_lockbit_sample_resolves(self):
        from backend.sample_data import resolve_sample
        result = resolve_sample("lockbit")
        assert result is not None, "lockbit sample could not be resolved"
        assert result["expected_verdict"] == "ransomware"
        assert result["path"].is_dir()

    def test_ryuk_sample_resolves(self):
        from backend.sample_data import resolve_sample
        result = resolve_sample("ryuk")
        assert result is not None, "ryuk sample could not be resolved"
        assert result["expected_verdict"] == "ransomware"
        assert result["path"].is_dir()

    def test_idle_sample_resolves(self):
        from backend.sample_data import resolve_sample
        result = resolve_sample("idle")
        assert result is not None, "idle sample could not be resolved"
        assert result["expected_verdict"] == "benign"
        assert result["path"].is_dir()

    def test_firefox_sample_resolves(self):
        from backend.sample_data import resolve_sample
        result = resolve_sample("firefox")
        assert result is not None, "firefox sample could not be resolved"
        assert result["expected_verdict"] == "benign"
        assert result["path"].is_dir()

    def test_unknown_sample_returns_none(self):
        from backend.sample_data import resolve_sample
        result = resolve_sample("not_a_real_sample_xyz")
        assert result is None

    def test_zip_sample_resolves(self):
        """zip resolves from bundled samples or the mounted research dataset."""
        from backend.sample_data import resolve_sample
        result = resolve_sample("zip")
        # zip resolves if either samples/benign_zip/ exists OR the full dataset is mounted
        # On this machine the full dataset IS mounted at C:/archive (1)/RanSMAP/dataset
        assert result is not None, (
            "zip sample could not be resolved. "
            "Either add samples/benign_zip/ with six CSV traces, "
            "or ensure the full research dataset is mounted."
        )
        assert result["expected_verdict"] == "benign"
        assert (result["path"] / "ata_write.csv").exists()


class TestSampleFolderContents:
    """Verify every bundled sample folder has all 6 required CSV files."""

    REQUIRED_CSVS = [
        "ata_read.csv", "ata_write.csv",
        "mem_read.csv", "mem_write.csv",
        "mem_readwrite.csv", "mem_exec.csv"
    ]

    @pytest.mark.parametrize("sample_id", ["wannacry", "conti", "lockbit", "ryuk", "idle", "firefox"])
    def test_sample_has_all_csvs(self, sample_id):
        from backend.sample_data import resolve_sample
        result = resolve_sample(sample_id)
        assert result is not None, f"Sample '{sample_id}' not available"
        path = result["path"]
        for csv_name in self.REQUIRED_CSVS:
            assert (path / csv_name).exists(), (
                f"Sample '{sample_id}' at {path} is missing {csv_name}"
            )

    @pytest.mark.parametrize("sample_id", ["wannacry", "conti", "lockbit", "ryuk", "idle", "firefox"])
    def test_sample_csvs_are_not_empty(self, sample_id):
        from backend.sample_data import resolve_sample
        result = resolve_sample(sample_id)
        assert result is not None
        path = result["path"]
        for csv_name in self.REQUIRED_CSVS:
            csv_path = path / csv_name
            if csv_path.exists():
                assert csv_path.stat().st_size > 0, (
                    f"Sample '{sample_id}' has empty file {csv_name}"
                )


class TestSampleCatalog:
    """Test the sample_catalog() function returns honest availability data."""

    def test_catalog_has_entries(self):
        from backend.sample_data import sample_catalog
        catalog = sample_catalog()
        assert len(catalog) > 0

    def test_catalog_marks_bundled_samples_as_available(self):
        from backend.sample_data import sample_catalog
        catalog = sample_catalog()
        by_id = {item["id"]: item for item in catalog}
        for sid in ["wannacry", "conti", "lockbit", "ryuk", "idle", "firefox"]:
            assert by_id[sid]["available"] is True, (
                f"Catalog incorrectly marks '{sid}' as unavailable"
            )

    def test_catalog_has_display_names(self):
        from backend.sample_data import sample_catalog
        for item in sample_catalog():
            assert item["display_name"], f"Missing display_name for sample {item['id']}"

    def test_catalog_has_expected_verdict(self):
        from backend.sample_data import sample_catalog
        ransomware_ids = {"wannacry", "conti", "lockbit", "ryuk", "revil", "darkside"}
        benign_ids = {"idle", "firefox", "zip", "office", "aescrypt", "sdelete"}
        for item in sample_catalog():
            if item["id"] in ransomware_ids:
                assert item["expected_verdict"] == "ransomware", (
                    f"Sample '{item['id']}' should be 'ransomware' but got '{item['expected_verdict']}'"
                )
            elif item["id"] in benign_ids:
                assert item["expected_verdict"] == "benign", (
                    f"Sample '{item['id']}' should be 'benign' but got '{item['expected_verdict']}'"
                )
