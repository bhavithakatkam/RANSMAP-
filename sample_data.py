"""Sample trace resolution with local-sample fallback.

The full RanSMAP dataset is optional in this checkout. The bundled sample
folders under ``samples/`` keep detection functional when the research
archive is not mounted.

Bundled samples (confirmed present):
  ransomware: ransomware_wannacry, ransomware_conti, ransomware_lockbit,
              ransomware_ryuk
  benign:     benign_firefox, benign_idle

NOTE on "zip": The Zip-Compression benign class exists in the full research
dataset (benign_zip) but is NOT bundled in this repository. If the ``zip``
sample is requested and neither the bundled folder nor the mounted dataset
contains it, the backend returns a clear 404 with an explanation.
When the full research dataset is mounted, ``zip`` resolves correctly.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import SAMPLES_DIR
from research.config import ORIGINAL_DIR

logger = logging.getLogger(__name__)

REQUIRED_TRACE = "ata_write.csv"

SAMPLE_ALIASES = {
    "idle":                 ["idle", "benign_idle"],
    "benign_idle":          ["benign_idle", "idle"],
    "firefox":              ["firefox", "benign_firefox"],
    "benign_firefox":       ["benign_firefox", "firefox"],
    "zip":                  ["zip", "benign_zip"],
    "benign_zip":           ["benign_zip", "zip"],
    "office":               ["office", "benign_office"],
    "benign_office":        ["benign_office", "office"],
    "aescrypt":             ["aescrypt", "benign_aescrypt"],
    "benign_aescrypt":      ["benign_aescrypt", "aescrypt"],
    "sdelete":              ["sdelete", "benign_sdelete"],
    "benign_sdelete":       ["benign_sdelete", "sdelete"],
    "wannacry":             ["wannacry", "ransomware_wannacry"],
    "ransomware_wannacry":  ["ransomware_wannacry", "wannacry"],
    "conti":                ["conti", "ransomware_conti"],
    "ransomware_conti":     ["ransomware_conti", "conti"],
    "lockbit":              ["lockbit", "ransomware_lockbit"],
    "ransomware_lockbit":   ["ransomware_lockbit", "lockbit"],
    "ryuk":                 ["ryuk", "ransomware_ryuk"],
    "ransomware_ryuk":      ["ransomware_ryuk", "ryuk"],
    "revil":                ["revil", "ransomware_revil"],
    "ransomware_revil":     ["ransomware_revil", "revil"],
    "darkside":             ["darkside", "ransomware_darkside"],
    "ransomware_darkside":  ["ransomware_darkside", "darkside"],
}

BENIGN_CLASSES = {"aescrypt", "firefox", "idle", "office", "sdelete", "zip"}
RANSOMWARE_CLASSES = {"conti", "darkside", "lockbit", "revil", "ryuk", "wannacry"}

# Human-readable display names for the sample catalog
SAMPLE_DISPLAY_NAMES = {
    "idle":      "Idle Windows (Benign)",
    "firefox":   "Firefox Browser (Benign)",
    "zip":       "Zip Compression (Benign)",
    "office":    "Microsoft Office (Benign)",
    "aescrypt":  "AESCrypt (Benign)",
    "sdelete":   "SDelete (Benign)",
    "wannacry":  "WannaCry (Ransomware)",
    "conti":     "Conti (Ransomware)",
    "lockbit":   "LockBit (Ransomware)",
    "ryuk":      "Ryuk (Ransomware)",
    "revil":     "REvil (Ransomware)",
    "darkside":  "DarkSide (Ransomware)",
}


def _find_local_sample(sample_id: str) -> Optional[Path]:
    """Looks for the sample in the bundled samples/ directory."""
    aliases = SAMPLE_ALIASES.get(sample_id, [sample_id])
    for alias in aliases:
        candidate = SAMPLES_DIR / alias
        if candidate.is_dir() and (candidate / REQUIRED_TRACE).is_file():
            return candidate
    return None


def _find_dataset_sample(sample_id: str) -> Optional[Path]:
    """Searches the mounted research dataset for the first matching execution."""
    aliases = SAMPLE_ALIASES.get(sample_id, [sample_id])
    if not ORIGINAL_DIR.exists():
        return None
    try:
        for cpu_dir in sorted(ORIGINAL_DIR.iterdir()):
            if not cpu_dir.is_dir():
                continue
            for ram_dir in sorted(cpu_dir.iterdir()):
                if not ram_dir.is_dir():
                    continue
                for class_dir in sorted(ram_dir.iterdir()):
                    if not class_dir.is_dir():
                        continue
                    if class_dir.name.lower() not in aliases:
                        continue
                    for exec_dir in sorted(class_dir.iterdir()):
                        if exec_dir.is_dir() and (exec_dir / REQUIRED_TRACE).exists():
                            return exec_dir
    except OSError as exc:
        logger.warning("Dataset scan failed for sample_id=%s: %s", sample_id, exc)
    return None


def _class_from_path(path: Path, sample_id: str) -> str:
    name = path.name.lower()
    if name.startswith("ransomware_") or name.startswith("benign_"):
        return name.split("_", 1)[1]
    return sample_id


def resolve_sample(sample_id: str) -> Optional[Dict[str, Any]]:
    """
    Returns a dict describing a usable sample execution directory, or None if
    the sample is not available locally or in the mounted research dataset.

    Returned keys:
      id              – canonical sample identifier
      path            – absolute Path to the execution directory
      class_name      – e.g. 'wannacry', 'firefox'
      expected_verdict – 'ransomware' or 'benign'
      source_name     – human-readable label for scan history
      origin          – 'bundled_sample' | 'research_dataset'
      display_name    – full display name (e.g. "WannaCry (Ransomware)")
    """
    normalized = (sample_id or "").strip().lower()
    if normalized not in SAMPLE_ALIASES:
        logger.warning("Unknown sample_id requested: %r", sample_id)
        return None

    local = _find_local_sample(normalized)
    if local:
        class_name = _class_from_path(local, normalized)
        expected = "benign" if class_name in BENIGN_CLASSES else "ransomware"
        return {
            "id": normalized,
            "path": local,
            "class_name": class_name,
            "expected_verdict": expected,
            "source_name": f"Bundled sample: {SAMPLE_DISPLAY_NAMES.get(normalized, class_name)}",
            "origin": "bundled_sample",
            "display_name": SAMPLE_DISPLAY_NAMES.get(normalized, class_name),
        }

    dataset = _find_dataset_sample(normalized)
    if dataset:
        class_name = _class_from_path(dataset.parent, normalized)
        expected = "benign" if class_name in BENIGN_CLASSES else "ransomware"
        return {
            "id": normalized,
            "path": dataset,
            "class_name": class_name,
            "expected_verdict": expected,
            "source_name": f"Research dataset: {SAMPLE_DISPLAY_NAMES.get(normalized, class_name)} ({dataset.name})",
            "origin": "research_dataset",
            "display_name": SAMPLE_DISPLAY_NAMES.get(normalized, class_name),
        }

    logger.info(
        "Sample '%s' is not available: no bundled folder in samples/ and research dataset "
        "not mounted at %s. To add it, place a directory named e.g. 'benign_zip' containing "
        "the six CSV traces (ata_read.csv, ata_write.csv, mem_read.csv, mem_write.csv, "
        "mem_readwrite.csv, mem_exec.csv) inside the samples/ folder.",
        normalized, ORIGINAL_DIR,
    )
    return None


def available_sample_ids() -> List[str]:
    """Returns all sample IDs that resolve to a usable execution directory."""
    return [
        sample_id
        for sample_id in SAMPLE_ALIASES
        if resolve_sample(sample_id) is not None
    ]


def sample_catalog() -> List[Dict[str, Any]]:
    """
    Returns the full catalog of known samples, marking each as available or not,
    along with individual channel CSV presence.
    """
    expected_channels = [
        "ata_read.csv",
        "ata_write.csv",
        "mem_read.csv",
        "mem_write.csv",
        "mem_readwrite.csv",
        "mem_exec.csv",
    ]
    catalog = []
    for sample_id in SAMPLE_ALIASES:
        resolved = resolve_sample(sample_id)
        expected = "benign" if sample_id in BENIGN_CLASSES else "ransomware"
        
        channels = {}
        if resolved and resolved.get("path") and resolved["path"].is_dir():
            p = resolved["path"]
            for ch in expected_channels:
                f = p / ch
                channels[ch] = f.is_file() and f.stat().st_size > 0
        else:
            channels = {ch: False for ch in expected_channels}
            
        present = [ch for ch, ok in channels.items() if ok]
        missing = [ch for ch, ok in channels.items() if not ok]
        csv_count = len(present)
        is_complete = len(missing) == 0 and resolved is not None

        catalog.append({
            "id": sample_id,
            "display_name": SAMPLE_DISPLAY_NAMES.get(sample_id, sample_id),
            "expected_verdict": expected,
            "available": resolved is not None and is_complete,
            "origin": resolved.get("origin") if resolved else None,
            "csv_count": csv_count,
            "total_channels": len(expected_channels),
            "channels": channels,
            "present_channels": present,
            "missing_channels": missing,
            "is_complete": is_complete,
            "note": (
                None if (resolved and is_complete) else
                f"Sample '{sample_id}' is not fully available ({csv_count}/6 channels). "
                f"Missing: {', '.join(missing)}. "
                f"Mount the full RanSMAP dataset or place the six CSV traces inside samples/."
            ),
        })
    return catalog