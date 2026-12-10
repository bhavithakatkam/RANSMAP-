"""
Dataset Manifest API Route for RanSMAP
Returns statistics and breakdown of the paper dataset plus approved researcher updates.
"""
from fastapi import APIRouter
from backend.config import RESEARCH_DATASET_DIR
from backend.database import count_datasets
from backend.schemas import DatasetManifestResponse
from backend.sample_data import sample_catalog

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])


def _researcher_dataset_stats():
    """Counts approved researcher traces that were added to the working dataset."""
    executions = 0
    csv_files = 0
    size_bytes = 0
    if RESEARCH_DATASET_DIR.exists():
        execution_dirs = set()
        try:
            for path in RESEARCH_DATASET_DIR.rglob("*.csv"):
                if not path.is_file():
                    continue
                csv_files += 1
                try:
                    size_bytes += path.stat().st_size
                except OSError:
                    pass
                if path.name.lower() == "ata_write.csv":
                    execution_dirs.add(path.parent)
            executions = len(execution_dirs)
        except OSError:
            pass
    return {
        "executions": executions,
        "csv_files": csv_files,
        "size_gb": round(size_bytes / (1024 ** 3), 4),
    }


@router.get("/manifest", response_model=DatasetManifestResponse)
def get_dataset_manifest():
    try:
        approved_submissions = count_datasets("approved")
    except Exception:
        approved_submissions = 0
    researcher = _researcher_dataset_stats()
    return DatasetManifestResponse(
        total_executions=1970 + researcher["executions"],
        total_csv_files=11819 + researcher["csv_files"],
        data_size_gb=round(160.26 + researcher["size_gb"], 2),
        groups={
            "original": {
                "purpose": "Baseline model training & cross-validation",
                "executions": 1440,
                "csv_files": 8639,
                "hardware": "Intel Celeron G3920 & Core i3 12100 with 5 DDR4 frequencies (1600-3200MHz), 8GB & 16GB",
                "classes": [
                    "WannaCry", "Ryuk", "REvil", "LockBit", "Darkside", "Conti",
                    "AESCrypt", "Firefox", "Idle", "Office", "SDelete", "Zip"
                ],
                "note": "1 file missing in raw archive: LockBit-20221006_16-38-01/ata_read.csv"
            },
            "extra": {
                "purpose": "Hardware variation impact evaluation (DDR5, i5, i7)",
                "executions": 360,
                "csv_files": 2160,
                "hardware": "Core i3 with DDR5-4800, Core i5 12500, Core i7 12700",
                "classes": [
                    "WannaCry", "Ryuk", "REvil", "LockBit", "Darkside", "Conti",
                    "AESCrypt", "Firefox", "Idle", "Office", "SDelete", "Zip"
                ]
            },
            "variants": {
                "purpose": "Conti ransomware variants temporal generalization (2020-2023)",
                "executions": 70,
                "csv_files": 420,
                "samples": [
                    "Conti #1 (2020-10)", "Conti #2 (2020-11)", "Conti #3 (2021-01)",
                    "Conti #4 (2021-02)", "Conti #5 (2022-01)", "Conti #6 (2022-03)",
                    "Conti #7 (2023-08)"
                ]
            },
            "mix": {
                "purpose": "Simultaneous benign + ransomware workload evaluation",
                "executions": 100,
                "csv_files": 600,
                "combinations": [
                    "Conti + AESCrypt", "Conti + SDelete", "Conti + Zip", "Conti + Firefox",
                    "REvil + AESCrypt", "REvil + SDelete", "REvil + Zip", "REvil + Firefox",
                    "REvil + Office", "REvil + Firefox + Office"
                ]
            },
            "researcher": {
                "purpose": "Approved researcher submissions added to the working dataset",
                "executions": researcher["executions"],
                "csv_files": researcher["csv_files"],
                "hardware": "Contributed by local researchers through the console",
            },
        },
        approved_submissions=approved_submissions,
    )


@router.get("/samples")
def get_sample_catalog():
    """
    Returns the catalog of bundled demo scan samples.

    Each entry contains:
      - id          : canonical sample ID (matches the frontend data-sample attribute)
      - display_name: human-readable label
      - verdict     : 'ransomware' | 'benign'
      - available   : whether the sample is physically present and usable right now
      - origin      : where the trace was resolved from ('bundled' | 'dataset' | null)
      - csv_count   : how many channel CSVs are present (0 if unavailable)
    """
    return {"samples": sample_catalog()}
