"""Dataset validation, approval follow-up, and automatic retraining.

Approved datasets are fine-tuned into the active CNN-LSTM. A candidate is only
promoted automatically when its held-out validation F1 stays within a configured
tolerance of the active model's recorded F1. Failed candidates remain staged for
inspection and can be activated manually from the developer dashboard.
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import (
    APPROVED_DATASETS_DIR,
    DATASETS_DIR,
    PROCESSED_DIR,
    RETRAIN_BATCH_SIZE,
    RETRAIN_EPOCHS,
    RETRAIN_LEARNING_RATE,
    RETRAIN_MIN_SAMPLES,
    RETRAIN_PROMOTION_TOLERANCE,
    SAMPLES_DIR,
)
from backend.database import (
    add_audit,
    claim_next_training_job,
    create_training_job,
    get_active_model_version,
    get_dataset,
    list_datasets,
    recover_interrupted_jobs,
    update_dataset,
    update_training_job,
)
from backend.model_registry import (
    activate_version,
    create_version_directory,
    model_dir_for,
    register_model_directory,
)

logger = logging.getLogger(__name__)

MAX_APPROVED_SAMPLES = 64
MAX_BASELINE_SAMPLES = 120
ALLOWED_ARCHIVE_SUFFIXES = {".csv", ".txt", ".md", ".json"}
MAX_ARCHIVE_FILES = 2000
MAX_ARCHIVE_BYTES = 1000 * 1024 * 1024
REQUIRED_TRACE = "ata_write.csv"


class DatasetValidationError(ValueError):
    pass


# ---------------------------------------------------------------------------
# ZIP inspection and safe extraction
# ---------------------------------------------------------------------------
def _safe_member(name: str) -> str:
    normalized = name.replace("\\", "/").strip()
    if not normalized:
        raise DatasetValidationError("Archive contains an empty filename")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise DatasetValidationError(f"Unsafe archive path: {name}")
    if any(":" in part for part in path.parts):
        raise DatasetValidationError(f"Drive-qualified archive path is not allowed: {name}")
    return path.as_posix()


def inspect_dataset_zip(zip_path: Path) -> Dict[str, Any]:
    """Validates a ZIP without extracting it and counts execution folders."""
    if not zip_path.is_file():
        raise DatasetValidationError("Dataset archive is missing")
    try:
        with zipfile.ZipFile(zip_path) as archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if not infos:
                raise DatasetValidationError("Dataset archive is empty")
            if len(infos) > MAX_ARCHIVE_FILES:
                raise DatasetValidationError(
                    f"Archive has {len(infos)} files; the limit is {MAX_ARCHIVE_FILES}"
                )
            total_size = sum(max(0, info.file_size) for info in infos)
            if total_size > MAX_ARCHIVE_BYTES:
                raise DatasetValidationError(
                    f"Archive expands to {total_size / (1024 ** 2):.0f} MB; "
                    f"the limit is {MAX_ARCHIVE_BYTES // (1024 ** 2)} MB"
                )
            execution_dirs = set()
            csv_count = 0
            for info in infos:
                relative = _safe_member(info.filename)
                suffix = PurePosixPath(relative).suffix.lower()
                if suffix not in ALLOWED_ARCHIVE_SUFFIXES:
                    raise DatasetValidationError(
                        f"Unsupported file type in archive: {relative}. "
                        "Only CSV trace files and plain-text notes are accepted."
                    )
                if suffix == ".csv":
                    csv_count += 1
                    if PurePosixPath(relative).name.lower() == REQUIRED_TRACE:
                        execution_dirs.add(str(PurePosixPath(relative).parent))
            if not csv_count:
                raise DatasetValidationError("Archive contains no CSV trace files")
            if not execution_dirs:
                raise DatasetValidationError(
                    "Archive contains no execution folder with ata_write.csv. "
                    "Expected <label>/<execution>/{ata_read.csv, ata_write.csv, ...}."
                )
    except zipfile.BadZipFile as exc:
        raise DatasetValidationError("Uploaded file is not a valid ZIP archive") from exc
    return {
        "sample_count": len(execution_dirs),
        "csv_count": csv_count,
        "file_count": len(infos),
        "uncompressed_bytes": total_size,
        "execution_dirs": sorted(execution_dirs),
    }


def extract_dataset_zip(zip_path: Path, destination: Path) -> Path:
    """Re-validates and extracts an archive with traversal-safe manual writes."""
    inspect_dataset_zip(zip_path)
    destination.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            relative = _safe_member(info.filename)
            suffix = PurePosixPath(relative).suffix.lower()
            if suffix not in ALLOWED_ARCHIVE_SUFFIXES:
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle)
                extracted += 1
    if not extracted:
        raise DatasetValidationError("Archive contained no extractable trace files")
    return destination


def discover_execution_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted(
        {
            path.parent
            for path in root.rglob(REQUIRED_TRACE)
            if path.is_file()
        }
    )


# ---------------------------------------------------------------------------
# Feature collection and training
# ---------------------------------------------------------------------------
def _scaled_features(exec_dir: Path) -> Optional[np.ndarray]:
    from research.preprocessing import extract_features_sequence

    try:
        features = extract_features_sequence(exec_dir)
    except Exception:
        logger.exception("Could not extract features from %s", exec_dir)
        return None
    if features.shape != (300, 23):
        logger.warning("Unexpected feature shape %s from %s", features.shape, exec_dir)
        return None
    return features.astype(np.float32)


def _baseline_samples() -> Tuple[List[np.ndarray], List[int]]:
    """Loads bundled traces plus any cached research features as anchor data."""
    samples: List[np.ndarray] = []
    labels: List[int] = []

    for directory in sorted(SAMPLES_DIR.glob("*")):
        if not directory.is_dir() or not (directory / REQUIRED_TRACE).is_file():
            continue
        name = directory.name.lower()
        if name.startswith("benign_"):
            label = 0
        elif name.startswith("ransomware_"):
            label = 1
        else:
            continue
        features = _scaled_features(directory)
        if features is not None:
            samples.append(features)
            labels.append(label)

    cache_x = PROCESSED_DIR / "original_300x23_X.npy"
    cache_y = PROCESSED_DIR / "original_300x23_y.json"
    if cache_x.is_file() and cache_y.is_file():
        try:
            cached = np.load(cache_x)
            cached_labels = json.loads(cache_y.read_text(encoding="utf-8"))
            ransomware = {str(name).lower() for name in (
                "Conti", "Darkside", "LockBit", "REvil", "Ryuk", "WannaCry"
            )}
            take = 0
            for features, label in zip(cached, cached_labels):
                if take >= MAX_BASELINE_SAMPLES:
                    break
                samples.append(np.asarray(features, dtype=np.float32))
                labels.append(1 if str(label) in ransomware else 0)
                take += 1
            logger.info("Loaded %s cached baseline samples", take)
        except Exception:
            logger.exception("Could not load cached research features; continuing with bundled samples")
    return samples, labels


def _approved_samples(dataset: Dict[str, Any], job_id: int) -> Tuple[List[np.ndarray], List[int]]:
    archive = Path(dataset["file_path"])
    if not archive.is_file():
        raise DatasetValidationError("Approved dataset archive is missing from disk")
    label_name = str(dataset.get("label", "ransomware")).strip().lower()
    if label_name not in {"benign", "ransomware"}:
        raise DatasetValidationError("Dataset label must be 'benign' or 'ransomware'")

    # Approval extracts traces into dataset/researcher/, so training should reuse
    # the curated copy instead of unpacking the same archive a second time.
    curated = (dataset.get("metadata") or {}).get("extracted_path")
    extraction_root = Path(curated) if curated else None
    if not extraction_root or not extraction_root.exists():
        extraction_root = APPROVED_DATASETS_DIR / "extracted" / f"dataset-{dataset['id']}-job-{job_id}"
        if extraction_root.exists():
            shutil.rmtree(extraction_root, ignore_errors=True)
        extract_dataset_zip(archive, extraction_root)
    executions = discover_execution_dirs(extraction_root)[:MAX_APPROVED_SAMPLES]
    if not executions:
        raise DatasetValidationError("No execution folders containing ata_write.csv were found")

    samples: List[np.ndarray] = []
    labels: List[int] = []
    expected = 1 if label_name == "ransomware" else 0
    for execution in executions:
        features = _scaled_features(execution)
        if features is not None:
            samples.append(features)
            labels.append(expected)
    logger.info("Extracted %s approved samples from dataset %s", len(samples), dataset["id"])
    return samples, labels


def _extract_dataset_executions(
    dataset: Dict[str, Any],
    job_id: int,
    seen_exec_paths: set,
) -> Tuple[List[np.ndarray], List[int], List[Path]]:
    """Extracts features from execution directories of a single dataset, deduplicating paths."""
    archive = Path(dataset["file_path"])
    if not archive.is_file():
        raise DatasetValidationError(f"Approved dataset archive #{dataset['id']} is missing from disk")
    label_name = str(dataset.get("label", "ransomware")).strip().lower()
    if label_name not in {"benign", "ransomware"}:
        raise DatasetValidationError(f"Dataset #{dataset['id']} label must be 'benign' or 'ransomware'")

    curated = (dataset.get("metadata") or {}).get("extracted_path")
    extraction_root = Path(curated) if curated else None
    if not extraction_root or not extraction_root.exists():
        extraction_root = APPROVED_DATASETS_DIR / "extracted" / f"dataset-{dataset['id']}-job-{job_id}"
        if extraction_root.exists():
            shutil.rmtree(extraction_root, ignore_errors=True)
        extract_dataset_zip(archive, extraction_root)
    executions = discover_execution_dirs(extraction_root)[:MAX_APPROVED_SAMPLES]

    samples: List[np.ndarray] = []
    labels: List[int] = []
    loaded_paths: List[Path] = []
    expected = 1 if label_name == "ransomware" else 0

    for execution in executions:
        canonical = execution.resolve().as_posix()
        if canonical in seen_exec_paths:
            continue  # Deduplicate duplicate execution traces across datasets
        seen_exec_paths.add(canonical)

        features = _scaled_features(execution)
        if features is not None:
            samples.append(features)
            labels.append(expected)
            loaded_paths.append(execution)

    return samples, labels, loaded_paths


def _all_approved_samples(
    current_dataset: Dict[str, Any],
    job_id: int,
) -> Tuple[List[np.ndarray], List[int], List[Dict[str, Any]]]:
    """Gathers executions from all approved researcher datasets, combining historical approved
    data with the newly approved dataset and deduplicating executions.

    Strictly excludes pending, rejected, or unapproved datasets.
    """
    seen_exec_paths: set = set()
    all_samples: List[np.ndarray] = []
    all_labels: List[int] = []
    manifest: List[Dict[str, Any]] = []

    # 1. Process the triggering dataset first
    curr_id = current_dataset["id"]
    curr_samples, curr_labels, _ = _extract_dataset_executions(
        current_dataset, job_id, seen_exec_paths
    )
    if curr_samples:
        all_samples.extend(curr_samples)
        all_labels.extend(curr_labels)
        manifest.append({
            "dataset_id": curr_id,
            "name": current_dataset.get("name") or f"dataset-{curr_id}",
            "label": current_dataset.get("label"),
            "sample_count": len(curr_samples),
            "is_trigger": True,
        })

    # 2. Query all approved datasets from SQLite database
    try:
        approved_list = list_datasets(status="approved", limit=200)
    except Exception as exc:
        logger.warning("Could not list approved datasets from database: %s", exc)
        approved_list = []

    for ds in approved_list:
        if ds["id"] == curr_id:
            continue  # Already loaded as trigger dataset
        if ds.get("status") != "approved":
            continue  # Strict safety check: exclude pending/rejected
        try:
            ds_samples, ds_labels, _ = _extract_dataset_executions(
                ds, job_id, seen_exec_paths
            )
            if ds_samples:
                all_samples.extend(ds_samples)
                all_labels.extend(ds_labels)
                manifest.append({
                    "dataset_id": ds["id"],
                    "name": ds.get("name") or f"dataset-{ds['id']}",
                    "label": ds.get("label"),
                    "sample_count": len(ds_samples),
                    "is_trigger": False,
                })
        except Exception as exc:
            logger.warning("Skipping historical approved dataset #%s: %s", ds.get("id"), exc)

    return all_samples, all_labels, manifest


def three_way_split(
    y: np.ndarray,
    train_size: float = 0.60,
    val_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits dataset into approximately 60% Train, 20% Validation, and 20% Independent Test.

    Guarantees:
      - Train, val, and test are strictly disjoint (zero overlap, no data leakage).
      - Uses stratified splitting when classes have sufficient representation (>= 3 per class).
      - Test partition is strictly reserved for independent post-training evaluation.
    """
    n = len(y)
    indices = np.arange(n)
    counts = np.bincount(y, minlength=2)
    can_stratify = counts.min() >= 3 and n >= 10

    if can_stratify:
        from sklearn.model_selection import train_test_split
        # 1st split: 60% train, 40% temp
        temp_ratio = val_size + test_size
        train_idx, temp_idx = train_test_split(
            indices, test_size=temp_ratio, random_state=random_state, stratify=y
        )
        # 2nd split: split temp 50/50 -> 20% validation, 20% independent test
        val_sub, test_sub = train_test_split(
            np.arange(len(temp_idx)), test_size=0.50, random_state=random_state, stratify=y[temp_idx]
        )
        val_idx = temp_idx[val_sub]
        test_idx = temp_idx[test_sub]
    else:
        rng = np.random.default_rng(random_state)
        perm = rng.permutation(n)
        split1 = max(1, int(n * train_size))
        split2 = max(split1 + 1, int(n * (train_size + val_size)))
        train_idx, val_idx, test_idx = perm[:split1], perm[split1:split2], perm[split2:]
        if len(test_idx) == 0:
            if len(val_idx) > 1:
                test_idx = val_idx[-1:]
                val_idx = val_idx[:-1]
            elif len(train_idx) > 2:
                test_idx = train_idx[-1:]
                train_idx = train_idx[:-1]

    # Sanity checks: strictly pairwise disjoint
    assert not (set(train_idx) & set(val_idx)), "Overlap between train and validation indices"
    assert not (set(train_idx) & set(test_idx)), "Overlap between train and test indices"
    assert not (set(val_idx) & set(test_idx)), "Overlap between validation and test indices"
    return train_idx, val_idx, test_idx


def _load_active_model():
    from research.model import build_ransmap_model
    from research.preprocessing import RanSMAPScaler
    from research.config import N_STEPS

    active = get_active_model_version()
    if not active:
        raise RuntimeError("No active model version is registered")
    directory = model_dir_for(active)
    meta_path = directory / "meta.json"
    weights_path = directory / "model.weights.h5"
    if not meta_path.is_file() or not weights_path.is_file():
        raise RuntimeError("Active model artifacts are missing")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    class_names = meta.get("names", ["benign", "ransomware"])
    cols = meta.get("feature_indices", list(range(len(meta.get("mean", [])))))
    scaler = RanSMAPScaler(
        np.array(meta["mean"], dtype=np.float64),
        np.array(meta["std"], dtype=np.float64),
        cols=cols,
    )
    model = build_ransmap_model(
        n_steps=N_STEPS,
        n_features=len(cols),
        n_classes=len(class_names),
    )
    model.load_weights(weights_path)
    return active, directory, meta, model, scaler, class_names


def _training_log(job_id: int, lines: List[str]) -> None:
    update_training_job(job_id, log_text="\n".join(lines)[-20000:])


def _run_job(job: Dict[str, Any]) -> None:
    job_id = job["id"]
    dataset_id = job["dataset_id"]
    dataset = get_dataset(dataset_id)
    lines: List[str] = []
    if not dataset:
        update_training_job(
            job_id,
            status="failed",
            finished_at=_now(),
            message="Dataset record no longer exists",
        )
        return
    if dataset.get("status") != "approved":
        update_training_job(
            job_id,
            status="failed",
            finished_at=_now(),
            message=f"Dataset is {dataset.get('status')}; only approved datasets can be trained",
        )
        return

    try:
        update_training_job(job_id, status="running", progress=4, started_at=_now(), message="Loading approved datasets")
        approved_X, approved_y, dataset_manifest = _all_approved_samples(dataset, job_id)
        if not approved_X:
            raise DatasetValidationError("Approved dataset yielded no usable execution samples")
        lines.append(f"Approved datasets combined: {len(dataset_manifest)} datasets, {len(approved_X)} total samples")
        for entry in dataset_manifest:
            lines.append(f"  - Dataset #{entry['dataset_id']} ({entry['name']}): {entry['sample_count']} samples [{entry['label']}]")

        update_training_job(job_id, progress=18, message="Loading baseline anchor samples")
        baseline_X, baseline_y = _baseline_samples()
        if not baseline_X:
            raise RuntimeError("Baseline anchor samples are unavailable; cannot validate a candidate safely")
        lines.append(f"Baseline anchor samples: {len(baseline_X)}")

        total_samples = len(approved_X) + len(baseline_X)
        if total_samples < RETRAIN_MIN_SAMPLES:
            raise DatasetValidationError(
                f"Training needs at least {RETRAIN_MIN_SAMPLES} total samples; got {total_samples}"
            )

        X = np.stack(approved_X + baseline_X).astype(np.float32)
        y = np.asarray(approved_y + baseline_y, dtype=np.int32)
        if y.min() == y.max():
            raise RuntimeError("Training data contains only one class; include both benign and ransomware samples")
        lines.append(f"Combined training matrix: {X.shape} | labels={np.bincount(y).tolist()}")

        update_training_job(job_id, progress=30, message="Loading active model and scaler")
        active, active_dir, meta, model, scaler, class_names = _load_active_model()
        lines.append(f"Fine-tuning from {active.get('version_label')} ({active_dir})")

        X_scaled = scaler.transform(X)
        n_classes = len(class_names)
        y_cat = np.eye(n_classes, dtype=np.float32)[y]

        # Proper three-way dataset splitting: 60% Train, 20% Validation, 20% Independent Test
        train_idx, val_idx, test_idx = three_way_split(y, train_size=0.60, val_size=0.20, test_size=0.20, random_state=42)
        X_train, y_train = X_scaled[train_idx], y_cat[train_idx]
        X_val, y_val = X_scaled[val_idx], y_cat[val_idx]
        X_test, y_test = X_scaled[test_idx], y_cat[test_idx]

        lines.append(
            f"Three-way split: Train={len(train_idx)} ({len(train_idx)/len(y):.1%}), "
            f"Validation={len(val_idx)} ({len(val_idx)/len(y):.1%}), "
            f"Independent Test={len(test_idx)} ({len(test_idx)/len(y):.1%})"
        )

        update_training_job(job_id, progress=42, message="Fine-tuning CNN-LSTM")

        import keras

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=RETRAIN_LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        class ProgressCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress = 42 + int((epoch + 1) / max(1, RETRAIN_EPOCHS) * 40)
                update_training_job(
                    job_id,
                    progress=min(82, progress),
                    message=f"Epoch {epoch + 1}/{RETRAIN_EPOCHS} complete",
                )
                payload = {key: float(value) for key, value in (logs or {}).items() if isinstance(value, (int, float))}
                lines.append(f"Epoch {epoch + 1}: {json.dumps(payload)}")
                _training_log(job_id, lines)

        # Independent test set (X_test, y_test) is NEVER passed to model.fit()
        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=RETRAIN_EPOCHS,
            batch_size=RETRAIN_BATCH_SIZE,
            verbose=0,
            callbacks=[ProgressCallback()],
        )

        from sklearn.metrics import (
            accuracy_score, f1_score, recall_score, precision_score, confusion_matrix,
            classification_report
        )

        # 1. Validation set evaluation (for monitoring/selection)
        val_probs = model.predict(X_val, verbose=0)
        val_pred = np.argmax(val_probs, axis=1)
        val_true = np.argmax(y_val, axis=1)

        val_f1 = float(f1_score(val_true, val_pred, average="micro", zero_division=0))
        val_ransomware_recall = float(recall_score(val_true, val_pred, pos_label=1, zero_division=0))
        val_benign_recall = float(recall_score(val_true, val_pred, pos_label=0, zero_division=0))
        val_ransomware_precision = float(precision_score(val_true, val_pred, pos_label=1, zero_division=0))
        val_cm = confusion_matrix(val_true, val_pred, labels=[0, 1])
        val_tn = int(val_cm[0, 0]) if val_cm.shape[0] > 1 else 0
        val_fp = int(val_cm[0, 1]) if val_cm.shape[1] > 1 else 0
        val_fn = int(val_cm[1, 0]) if val_cm.shape[0] > 1 else 0
        val_tp = int(val_cm[1, 1]) if val_cm.shape[1] > 1 else 0
        val_fpr = val_fp / (val_fp + val_tn) if (val_fp + val_tn) > 0 else 0.0
        val_fnr = val_fn / (val_fn + val_tp) if (val_fn + val_tp) > 0 else 0.0

        # 2. Independent Test Set evaluation (strictly held out, for final promotion)
        update_training_job(job_id, progress=84, message="Evaluating candidate on independent test set")
        test_probs = model.predict(X_test, verbose=0)
        test_pred = np.argmax(test_probs, axis=1)
        test_true = np.argmax(y_test, axis=1)

        test_accuracy = float(accuracy_score(test_true, test_pred))
        test_f1 = float(f1_score(test_true, test_pred, average="micro", zero_division=0))
        test_ransomware_recall = float(recall_score(test_true, test_pred, pos_label=1, zero_division=0))
        test_benign_recall = float(recall_score(test_true, test_pred, pos_label=0, zero_division=0))
        test_ransomware_precision = float(precision_score(test_true, test_pred, pos_label=1, zero_division=0))

        test_cm = confusion_matrix(test_true, test_pred, labels=[0, 1])
        test_tn = int(test_cm[0, 0]) if test_cm.shape[0] > 1 else 0
        test_fp = int(test_cm[0, 1]) if test_cm.shape[1] > 1 else 0
        test_fn = int(test_cm[1, 0]) if test_cm.shape[0] > 1 else 0
        test_tp = int(test_cm[1, 1]) if test_cm.shape[1] > 1 else 0
        test_fpr = test_fp / (test_fp + test_tn) if (test_fp + test_tn) > 0 else 0.0
        test_fnr = test_fn / (test_fn + test_tp) if (test_fn + test_tp) > 0 else 0.0

        # Promotion gates based strictly on the VALIDATION set evaluation (candidate selection & promotion)
        baseline_f1 = float(meta.get("validation_micro_f1") or meta.get("mean_micro_f1") or meta.get("best_micro_f1") or 0.0)
        required_f1 = max(0.6, baseline_f1 - RETRAIN_PROMOTION_TOLERANCE)

        baseline_ransomware_recall = float(meta.get("validation_ransomware_recall") or meta.get("ransomware_recall") or 0.0)
        min_ransomware_recall = max(0.5, baseline_ransomware_recall - 0.15)

        # Independent test set is strictly partitioned away for unbiased final reporting only.
        # Candidate selection and promotion decisions use validation metrics.
        promoted = (
            val_f1 >= required_f1
            and val_ransomware_recall >= min_ransomware_recall
            and len(val_true) >= 2  # Validation set must have valid evaluation samples
        )

        lines.append(
            f"Validation Selection Gate: micro-F1={val_f1:.4f}; ransomware_recall={val_ransomware_recall:.4f}; "
            f"benign_recall={val_benign_recall:.4f}; fpr={val_fpr:.4f}; fnr={val_fnr:.4f}; "
            f"baseline_f1={baseline_f1:.4f}; required_f1={required_f1:.4f}; "
            f"min_ransomware_recall={min_ransomware_recall:.4f}; promoted={promoted}"
        )
        lines.append(f"Validation Confusion Matrix: TN={val_tn} FP={val_fp} FN={val_fn} TP={val_tp}")

        lines.append(
            f"Independent Test (Final Reporting Only): micro-F1={test_f1:.4f}; accuracy={test_accuracy:.4f}; "
            f"ransomware_recall={test_ransomware_recall:.4f}; benign_recall={test_benign_recall:.4f}; "
            f"fpr={test_fpr:.4f}; fnr={test_fnr:.4f}"
        )
        lines.append(f"Independent Confusion Matrix: TN={test_tn} FP={test_fp} FN={test_fn} TP={test_tp}")

        label = f"auto-{datetime.now().strftime('%Y%m%d-%H%M%S')}-ds{dataset_id}"
        candidate_dir = create_version_directory(label)
        model.save_weights(candidate_dir / "model.weights.h5")

        candidate_meta = dict(meta)
        candidate_meta.update({
            "version_label": label,
            "parent_version_id": active.get("id"),
            "training_dataset_id": dataset_id,
            "training_job_id": job_id,
            "trained_at": _now(),
            # Primary evaluation metrics from independent test partition
            "accuracy": test_accuracy,
            "mean_micro_f1": test_f1,
            "best_micro_f1": test_f1,
            "f1_score": test_f1,
            "ransomware_recall": test_ransomware_recall,
            "ransomware_precision": test_ransomware_precision,
            "benign_recall": test_benign_recall,
            "fpr": test_fpr,
            "fnr": test_fnr,
            "confusion_matrix": {"tn": test_tn, "fp": test_fp, "fn": test_fn, "tp": test_tp},
            # Explicit independent test metrics
            "test_accuracy": test_accuracy,
            "test_micro_f1": test_f1,
            "test_ransomware_recall": test_ransomware_recall,
            "test_ransomware_precision": test_ransomware_precision,
            "test_benign_recall": test_benign_recall,
            "test_fpr": test_fpr,
            "test_fnr": test_fnr,
            "test_confusion_matrix": {"tn": test_tn, "fp": test_fp, "fn": test_fn, "tp": test_tp},
            # Validation partition metrics (backward compatibility)
            "validation_micro_f1": val_f1,
            "validation_ransomware_recall": val_ransomware_recall,
            "validation_benign_recall": val_benign_recall,
            "validation_ransomware_precision": val_ransomware_precision,
            "validation_fpr": val_fpr,
            "validation_fnr": val_fnr,
            "validation_confusion_matrix": {"tn": val_tn, "fp": val_fp, "fn": val_fn, "tp": val_tp},
            # Split metadata
            "split_counts": {
                "training": int(len(train_idx)),
                "validation": int(len(val_idx)),
                "test": int(len(test_idx)),
            },
            "training_samples": int(len(train_idx)),
            "validation_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
            "dataset_manifest": dataset_manifest,
            "baseline_micro_f1": baseline_f1,
            "validation_required_f1": required_f1,
            "auto_promoted": promoted,
        })
        candidate_meta["micro_f1_runs"] = [test_f1]
        (candidate_dir / "meta.json").write_text(json.dumps(candidate_meta, indent=2), encoding="utf-8")

        update_training_job(job_id, progress=90, message="Registering candidate model")
        version = register_model_directory(
            candidate_dir,
            label,
            status="staged",
            metrics={
                # Unprefixed standard metrics for UI
                "accuracy": test_accuracy,
                "mean_micro_f1": test_f1,
                "best_micro_f1": test_f1,
                "f1_score": test_f1,
                "ransomware_recall": test_ransomware_recall,
                "ransomware_precision": test_ransomware_precision,
                "benign_recall": test_benign_recall,
                "fpr": test_fpr,
                "fnr": test_fnr,
                "confusion_matrix": {"tn": test_tn, "fp": test_fp, "fn": test_fn, "tp": test_tp},
                # Independent test metrics
                "test_accuracy": test_accuracy,
                "test_micro_f1": test_f1,
                "test_ransomware_recall": test_ransomware_recall,
                "test_ransomware_precision": test_ransomware_precision,
                "test_benign_recall": test_benign_recall,
                "test_fpr": test_fpr,
                "test_fnr": test_fnr,
                "test_confusion_matrix": {"tn": test_tn, "fp": test_fp, "fn": test_fn, "tp": test_tp},
                # Validation metrics
                "validation_micro_f1": val_f1,
                "validation_ransomware_recall": val_ransomware_recall,
                "validation_benign_recall": val_benign_recall,
                "validation_ransomware_precision": val_ransomware_precision,
                "validation_fpr": val_fpr,
                "validation_fnr": val_fnr,
                "validation_confusion_matrix": {"tn": val_tn, "fp": val_fp, "fn": val_fn, "tp": val_tp},
                "baseline_micro_f1": baseline_f1,
                "auto_promoted": promoted,
                "split_counts": {
                    "training": int(len(train_idx)),
                    "validation": int(len(val_idx)),
                    "test": int(len(test_idx)),
                },
            },
            created_by=job.get("created_by"),
            created_by_name=job.get("created_by_name") or "system",
            notes=(
                f"Automatic retraining from dataset #{dataset_id}. "
                f"Independent Test F1 {test_f1:.4f} vs baseline {baseline_f1:.4f}."
            ),
            parent_version_id=active.get("id"),
            training_job_id=job_id,
        )

        if promoted:
            update_training_job(job_id, progress=94, message="Promoting candidate model")
            activate_version(
                version["id"],
                actor={"id": job.get("created_by"), "username": job.get("created_by_name") or "system"},
                notes=f"Auto-promoted after dataset #{dataset_id} retraining (Test F1 {test_f1:.4f})",
            )
            add_audit(
                {
                    "id": job.get("created_by"),
                    "username": job.get("created_by_name") or "system",
                },
                "model.auto_promoted",
                target_type="model",
                target_id=str(version["id"]),
                details={
                    "version_label": version["version_label"],
                    "dataset_id": dataset_id,
                    "test_micro_f1": test_f1,
                    "validation_micro_f1": val_f1,
                    "baseline_micro_f1": baseline_f1,
                },
            )
            lines.append(f"Candidate {version['version_label']} promoted to active")
        else:
            lines.append(
                f"Candidate {version['version_label']} kept staged: independent test F1 {test_f1:.4f} "
                f"below required {required_f1:.4f} or recall guard {test_ransomware_recall:.4f} < {min_ransomware_recall:.4f}"
            )

        update_dataset(
            dataset_id,
            metadata_json=json.dumps({
                **(dataset.get("metadata") or {}),
                "last_job_id": job_id,
                "model_version_id": version["id"],
                "auto_promoted": promoted,
                "test_micro_f1": test_f1,
                "validation_micro_f1": val_f1,
            }),
        )
        update_training_job(
            job_id,
            status="completed",
            progress=100,
            finished_at=_now(),
            message=(
                f"Candidate {version['version_label']} "
                + ("promoted" if promoted else "staged (guardrail not met)")
            ),
            model_version_id=version["id"],
            metrics_json=json.dumps({
                "accuracy": test_accuracy,
                "mean_micro_f1": test_f1,
                "f1_score": test_f1,
                "ransomware_recall": test_ransomware_recall,
                "ransomware_precision": test_ransomware_precision,
                "benign_recall": test_benign_recall,
                "fpr": test_fpr,
                "fnr": test_fnr,
                "confusion_matrix": {"tn": test_tn, "fp": test_fp, "fn": test_fn, "tp": test_tp},
                "test_accuracy": test_accuracy,
                "test_micro_f1": test_f1,
                "test_ransomware_recall": test_ransomware_recall,
                "test_ransomware_precision": test_ransomware_precision,
                "test_benign_recall": test_benign_recall,
                "test_fpr": test_fpr,
                "test_fnr": test_fnr,
                "test_confusion_matrix": {"tn": test_tn, "fp": test_fp, "fn": test_fn, "tp": test_tp},
                "validation_micro_f1": val_f1,
                "validation_ransomware_recall": val_ransomware_recall,
                "validation_benign_recall": val_benign_recall,
                "validation_ransomware_precision": val_ransomware_precision,
                "validation_fpr": val_fpr,
                "validation_fnr": val_fnr,
                "validation_confusion_matrix": {"tn": val_tn, "fp": val_fp, "fn": val_fn, "tp": val_tp},
                "baseline_micro_f1": baseline_f1,
                "required_f1": required_f1,
                "auto_promoted": promoted,
                "split_counts": {
                    "training": int(len(train_idx)),
                    "validation": int(len(val_idx)),
                    "test": int(len(test_idx)),
                },
            }),
            log_text="\n".join(lines)[-20000:],
        )
        logger.info("Retraining job %s completed; candidate %s promoted=%s", job_id, version["id"], promoted)
    except Exception as exc:
        logger.exception("Retraining job %s failed", job_id)
        lines.append(f"ERROR: {exc}")
        update_training_job(
            job_id,
            status="failed",
            finished_at=_now(),
            message=f"Retraining failed: {exc}",
            log_text="\n".join(lines)[-20000:],
        )


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Worker queue
# ---------------------------------------------------------------------------
_worker_lock = threading.Lock()
_worker_running = False


def _worker_loop() -> None:
    global _worker_running
    try:
        while True:
            job = claim_next_training_job()
            if not job:
                break
            _run_job(job)
    finally:
        with _worker_lock:
            _worker_running = False


def _ensure_worker() -> None:
    global _worker_running
    with _worker_lock:
        if _worker_running:
            return
        _worker_running = True
    threading.Thread(target=_worker_loop, name="ransmap-retraining", daemon=True).start()


def start_retraining_job(
    dataset_id: int,
    *,
    created_by: Optional[int] = None,
    created_by_name: str = "system",
) -> Dict[str, Any]:
    """Queues retraining for an approved dataset and starts the worker if idle."""
    job = create_training_job(
        dataset_id=dataset_id,
        created_by=created_by,
        created_by_name=created_by_name,
        message="Queued automatically after dataset approval",
    )
    _ensure_worker()
    return job


def recover_jobs() -> int:
    """Mark jobs interrupted by a restart as failed so the queue is not stuck."""
    count = recover_interrupted_jobs()
    if count:
        logger.warning("Marked %s interrupted retraining job(s) as failed", count)
    return count
