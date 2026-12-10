"""
RanSMAP Hardware Impact Evaluation Script
Evaluates baseline model on extra/ dataset (Paper Section 6.3 & Table 2).
Tests DDR5 RAM generation and Core i5 / i7 CPU scaling effects.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from research.config import EXTRA_DIR, PROCESSED_DIR, SAVED_MODELS_DIR, BENIGN_CLASSES, ALL_CLASSES, N_STEPS, TD, TW, EPSILON
from research.preprocessing import extract_features_sequence, RanSMAPScaler
from research.model import build_ransmap_model


def find_extra_executions(extra_dir: Path) -> List[Tuple[Path, str, str]]:
    """Returns (path, class_name, hardware_subgroup)"""
    results = []
    if not extra_dir.exists():
        raise FileNotFoundError(f"Extra directory not found: {extra_dir}")

    for cpu_dir in extra_dir.iterdir():
        if not cpu_dir.is_dir():
            continue
        for ram_dir in cpu_dir.iterdir():
            if not ram_dir.is_dir():
                continue
            hw_name = f"{cpu_dir.name}/{ram_dir.name}"
            for class_dir in ram_dir.iterdir():
                if not class_dir.is_dir() or class_dir.name not in ALL_CLASSES:
                    continue
                class_name = class_dir.name
                for exec_dir in class_dir.iterdir():
                    if exec_dir.is_dir() and (exec_dir / "ata_write.csv").exists():
                        results.append((exec_dir, class_name, hw_name))
    return results


def _extract_worker(item):
    p_str, lbl, hw = item
    feats = extract_features_sequence(Path(p_str), td=TD, tw=TW, epsilon=EPSILON)
    return feats, lbl, hw


def evaluate_hardware(model_dir: Path):
    meta = json.loads((model_dir / "meta.json").read_text())
    mode = meta["mode"]
    class_names = meta["names"]
    cols = meta["feature_indices"]

    print(f"[Hardware Eval] Scanning {EXTRA_DIR}...")
    execs = find_extra_executions(EXTRA_DIR)
    print(f"[Hardware Eval] Found {len(execs)} executions across hardware subgroups.")

    cache_x = PROCESSED_DIR / "extra_X.npy"
    cache_meta = PROCESSED_DIR / "extra_meta.json"

    if cache_x.exists() and cache_meta.exists():
        X = np.load(cache_x)
        items = json.loads(cache_meta.read_text())
        labels = [it["label"] for it in items]
        hw_groups = [it["hw"] for it in items]
    else:
        tasks = [(str(p), lbl, hw) for p, lbl, hw in execs]
        with ProcessPoolExecutor(max_workers=4) as executor:
            res = list(executor.map(_extract_worker, tasks, chunksize=16))
        X = np.stack([r[0] for r in res]).astype(np.float32)
        labels = [r[1] for r in res]
        hw_groups = [r[2] for r in res]
        np.save(cache_x, X)
        cache_meta.write_text(json.dumps([{"label": l, "hw": h} for l, h in zip(labels, hw_groups)]))

    scaler = RanSMAPScaler(np.array(meta["mean"]), np.array(meta["std"]), cols=cols)
    X_scaled = scaler.transform(X)

    if mode == "binary":
        y_int = np.array([0 if lbl in BENIGN_CLASSES else 1 for lbl in labels], dtype=np.int32)
    else:
        y_int = np.array([class_names.index(lbl) for lbl in labels], dtype=np.int32)

    model = build_ransmap_model(n_steps=N_STEPS, n_features=len(cols), n_classes=len(class_names))
    model.load_weights(model_dir / "model.weights.h5")

    probs = model.predict(X_scaled, verbose=0)
    preds = np.argmax(probs, axis=-1)

    print("\n=======================================================")
    print("RanSMAP Hardware Configuration Evaluation (Paper Section 6.3)")
    print(f"Overall Extra Micro-F1: {f1_score(y_int, preds, average='micro'):.4f}")
    print("-------------------------------------------------------")

    # Subgroup breakdown
    df = pd.DataFrame({"hw": hw_groups, "y_true": y_int, "y_pred": preds})
    for hw, sub in df.groupby("hw"):
        f1 = f1_score(sub["y_true"], sub["y_pred"], average="micro")
        print(f"Subgroup: {hw:<30s} -> Micro-F1: {f1:.4f} ({f1 * 100:.2f}%) [n={len(sub)}]")
    print("=======================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate on extra/ hardware dataset")
    parser.add_argument("--model-dir", type=str, default=str(SAVED_MODELS_DIR / "baseline_binary"))
    args = parser.parse_args()
    evaluate_hardware(Path(args.model_dir))


if __name__ == "__main__":
    main()
