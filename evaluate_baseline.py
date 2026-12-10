"""
RanSMAP Baseline Evaluation Script
Evaluates trained models against the held-out test split of original/ (Paper Section 6.1).
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from research.config import ORIGINAL_DIR, PROCESSED_DIR, SAVED_MODELS_DIR, BENIGN_CLASSES, ALL_CLASSES, RANDOM_SEED, N_STEPS
from research.train import load_or_extract_dataset
from research.preprocessing import RanSMAPScaler
from research.model import build_ransmap_model


def evaluate_baseline(model_dir: Path, seed: int = RANDOM_SEED):
    meta_path = model_dir / "meta.json"
    weights_path = model_dir / "model.weights.h5"
    if not (meta_path.exists() and weights_path.exists()):
        raise FileNotFoundError(f"Missing artifacts in {model_dir}")

    meta = json.loads(meta_path.read_text())
    mode = meta["mode"]
    class_names = meta["names"]
    cols = meta["feature_indices"]

    X, labels = load_or_extract_dataset(ORIGINAL_DIR, PROCESSED_DIR)

    if mode == "binary":
        y_int = np.array([0 if lbl in BENIGN_CLASSES else 1 for lbl in labels], dtype=np.int32)
    else:
        y_int = np.array([class_names.index(lbl) for lbl in labels], dtype=np.int32)

    indices = np.arange(len(y_int))
    _, idx_test = train_test_split(indices, test_size=0.2, stratify=y_int, random_state=seed)

    scaler = RanSMAPScaler(np.array(meta["mean"]), np.array(meta["std"]), cols=cols)
    X_test = scaler.transform(X[idx_test])
    y_test = y_int[idx_test]

    model = build_ransmap_model(
        n_steps=N_STEPS,
        n_features=len(cols),
        n_classes=len(class_names)
    )
    model.load_weights(weights_path)

    probs = model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=-1)

    micro_f1 = f1_score(y_test, preds, average="micro")
    print("\n=======================================================")
    print(f"RanSMAP Baseline Evaluation ({mode.upper()})")
    print(f"Model: {model_dir.name}")
    print(f"Test samples: {len(idx_test)}")
    print(f"Micro-F1 Score: {micro_f1:.4f} ({micro_f1 * 100:.2f}%)")
    print(f"Paper Reference: {meta.get('paper_reference_f1', 0.978):.4f}")
    print("=======================================================\n")

    print(classification_report(y_test, preds, target_names=class_names, digits=4, zero_division=0))
    cm = confusion_matrix(y_test, preds)
    print("Confusion Matrix:")
    print(pd.DataFrame(cm, index=class_names, columns=class_names))


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline model on original/ test set")
    parser.add_argument("--model-dir", type=str, default=str(SAVED_MODELS_DIR / "baseline_binary"))
    args = parser.parse_args()
    evaluate_baseline(Path(args.model_dir))


if __name__ == "__main__":
    main()
