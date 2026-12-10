"""
RanSMAP Baseline Detector Training Pipeline
Trains the 1D-CNN + Stacked LSTM model on original/ executions.
Based on Section 5 & 6.1 of Hirano & Kobayashi (2025).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from research.tf_compat import prepare_tensorflow

# Must run before importing Keras/TensorFlow on Windows.
prepare_tensorflow()

import keras

from research.config import (
    ORIGINAL_DIR, PROCESSED_DIR, SAVED_MODELS_DIR,
    RANSOMWARE_CLASSES, BENIGN_CLASSES, ALL_CLASSES, BINARY_CLASSES,
    CONV_KERNEL_SIZE, MAX_POOL_SIZE, LSTM_UNITS,
    BATCH_SIZE, EPOCHS, EARLY_STOPPING_PATIENCE, REPEATS, RANDOM_SEED,
    TD, TW, EPSILON, N_STEPS, N_FEATURES
)
from research.features import FEATURE_SETS
from research.preprocessing import extract_features_sequence, fit_scaler, RanSMAPScaler
from research.model import build_ransmap_model


def find_original_executions(root_dir: Path) -> List[Tuple[Path, str]]:
    """
    Scans original/ folder structure:
    root_dir/<cpu>/<ram_config>/<class_name>/<execution_timestamp>/
    Returns list of (execution_path, class_name).
    """
    executions = []
    if not root_dir.exists():
        raise FileNotFoundError(f"Original dataset directory not found at: {root_dir}")

    for cpu_dir in root_dir.iterdir():
        if not cpu_dir.is_dir():
            continue
        for ram_dir in cpu_dir.iterdir():
            if not ram_dir.is_dir():
                continue
            for class_dir in ram_dir.iterdir():
                if not class_dir.is_dir() or class_dir.name not in ALL_CLASSES:
                    continue
                class_name = class_dir.name
                for exec_dir in class_dir.iterdir():
                    if exec_dir.is_dir() and (exec_dir / "ata_write.csv").exists():
                        executions.append((exec_dir, class_name))

    return executions


def _extract_worker(item: Tuple[str, str, float, float, float]) -> Tuple[np.ndarray, str]:
    path_str, label, td, tw, eps = item
    feats = extract_features_sequence(Path(path_str), td=td, tw=tw, epsilon=eps)
    return feats, label


def load_or_extract_dataset(
    root_dir: Path,
    processed_dir: Path,
    cache_name: str = "original_300x23",
    max_workers: int = 4
) -> Tuple[np.ndarray, List[str]]:
    """Loads pre-extracted numpy cache or processes raw CSVs across workers."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_x = processed_dir / f"{cache_name}_X.npy"
    cache_y = processed_dir / f"{cache_name}_y.json"

    if cache_x.exists() and cache_y.exists():
        print(f"[Dataset] Loading cached features from {cache_x}...")
        X = np.load(cache_x)
        labels = json.loads(cache_y.read_text())
        print(f"[Dataset] Loaded {len(labels)} samples with shape {X.shape}")
        return X, labels

    print(f"[Dataset] Scanning {root_dir} for execution directories...")
    executions = find_original_executions(root_dir)
    print(f"[Dataset] Found {len(executions)} valid executions.")

    tasks = [(str(p), lbl, TD, TW, EPSILON) for p, lbl in executions]
    print(f"[Dataset] Extracting 23 features over 300 steps using {max_workers} processes...")
    t0 = time.time()

    feats_list = []
    labels_list = []

    # Use multiprocessing for rapid extraction across CPU cores
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for idx, (feats, lbl) in enumerate(executor.map(_extract_worker, tasks, chunksize=16)):
            feats_list.append(feats)
            labels_list.append(lbl)
            if (idx + 1) % 100 == 0 or (idx + 1) == len(tasks):
                elapsed = time.time() - t0
                print(f"  Processed {idx + 1}/{len(tasks)} executions ({elapsed:.1f}s)")

    X = np.stack(feats_list).astype(np.float32)
    labels = labels_list

    # Save to disk cache
    np.save(cache_x, X)
    cache_y.write_text(json.dumps(labels))
    print(f"[Dataset] Cached {len(labels)} samples to {cache_x}")
    return X, labels


def train(
    mode: str = "binary",
    feature_subset: str = "all",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    patience: int = EARLY_STOPPING_PATIENCE,
    repeats: int = REPEATS,
    output_dir: Path = SAVED_MODELS_DIR / "baseline_binary",
    seed: int = RANDOM_SEED
):
    """Executes the 5-run training procedure and saves the best model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cols = FEATURE_SETS[feature_subset]

    # 1. Load data
    X, labels = load_or_extract_dataset(ORIGINAL_DIR, PROCESSED_DIR)

    # 2. Encode labels
    if mode == "binary":
        class_names = BINARY_CLASSES
        y_int = np.array([0 if lbl in BENIGN_CLASSES else 1 for lbl in labels], dtype=np.int32)
    else:
        class_names = ALL_CLASSES
        y_int = np.array([class_names.index(lbl) for lbl in labels], dtype=np.int32)

    n_classes = len(class_names)

    # 3. Stratified 80/20 train/test split (paper Section 6.1)
    indices = np.arange(len(y_int))
    idx_train, idx_test = train_test_split(
        indices, test_size=0.2, stratify=y_int, random_state=seed
    )

    # 4. Standardisation (fitted on training partition only)
    mean, std = fit_scaler(X[idx_train], cols=cols)
    scaler = RanSMAPScaler(mean, std, cols=cols)

    X_train = scaler.transform(X[idx_train])
    X_test = scaler.transform(X[idx_test])

    y_train_cat = keras.utils.to_categorical(y_int[idx_train], num_classes=n_classes)
    y_test_raw = y_int[idx_test]

    print(f"\n=======================================================")
    print(f"RanSMAP CNN-LSTM Baseline Training (Paper Section 6.1)")
    print(f"Mode: {mode.upper()} ({n_classes} classes) | Features: {feature_subset} ({len(cols)} dimensions)")
    print(f"Train samples: {len(idx_train)} | Test samples: {len(idx_test)}")
    print(f"Repeats: {repeats} runs | Epochs: {epochs} | Batch size: {batch_size}")
    print(f"=======================================================\n")

    f1_runs = []
    best_model = None
    best_f1 = -1.0
    best_preds = None

    for r in range(repeats):
        run_seed = seed + r * 13
        keras.utils.set_random_seed(run_seed)

        model = build_ransmap_model(
            n_steps=N_STEPS,
            n_features=len(cols),
            n_classes=n_classes,
            kernel_size=CONV_KERNEL_SIZE,
            pool_size=MAX_POOL_SIZE,
            lstm_units=LSTM_UNITS
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
                verbose=0
            )
        ]

        print(f"[Run {r + 1}/{repeats}] Training with seed {run_seed}...")
        model.fit(
            X_train, y_train_cat,
            validation_split=0.1,  # 10% validation split for early stopping
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0
        )

        # Evaluate on test set
        probs = model.predict(X_test, verbose=0)
        preds = np.argmax(probs, axis=-1)
        micro_f1 = float(f1_score(y_test_raw, preds, average="micro"))
        f1_runs.append(micro_f1)

        print(f"  -> Run {r + 1} Test Micro-F1: {micro_f1:.4f} ({micro_f1 * 100:.2f}%)")

        if micro_f1 > best_f1:
            best_f1 = micro_f1
            best_model = model
            best_preds = preds

    mean_f1 = float(np.mean(f1_runs))
    std_f1 = float(np.std(f1_runs))

    print(f"\n-------------------------------------------------------")
    print(f"Final Micro-F1 across {repeats} runs:")
    print(f"  Mean: {mean_f1:.4f} ({mean_f1 * 100:.2f}%) | Std: {std_f1:.4f}")
    print(f"  Best Run: {best_f1:.4f} ({best_f1 * 100:.2f}%)")
    print(f"-------------------------------------------------------\n")

    # Classification report
    print("Best Model Classification Report:")
    report = classification_report(
        y_test_raw, best_preds, target_names=class_names, digits=4, zero_division=0
    )
    print(report)

    # Confusion matrix
    cm = confusion_matrix(y_test_raw, best_preds)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(output_dir / "confusion_matrix.csv")

    # Save best model weights
    best_model.save_weights(output_dir / "model.weights.h5")

    # Save meta.json
    meta = {
        "mode": mode,
        "features": feature_subset,
        "feature_indices": cols,
        "n_steps": N_STEPS,
        "td": TD,
        "tw": TW,
        "names": class_names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "micro_f1_runs": f1_runs,
        "mean_micro_f1": mean_f1,
        "std_micro_f1": std_f1,
        "best_micro_f1": best_f1,
        "paper_reference_f1": 0.978 if mode == "binary" else 0.942
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Done] Artifacts saved in: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="RanSMAP Baseline Detector Training")
    parser.add_argument("--mode", choices=["binary", "multi"], default="binary")
    parser.add_argument("--features", choices=["all", "storage", "memory"], default="all")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)

    args = parser.parse_args()

    out_path = Path(args.out) if args.out else SAVED_MODELS_DIR / f"baseline_{args.mode}"
    train(
        mode=args.mode,
        feature_subset=args.features,
        epochs=args.epochs,
        batch_size=args.batch,
        patience=args.patience,
        repeats=args.repeats,
        output_dir=out_path,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
