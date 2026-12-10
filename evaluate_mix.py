"""
RanSMAP Simultaneous Execution Evaluation Script
Evaluates baseline model on mix/ dataset (Paper Section 6.5 & Table 7).
Tests detection resilience when ransomware runs concurrently with benign tools.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd

from research.config import MIX_DIR, PROCESSED_DIR, SAVED_MODELS_DIR, N_STEPS, TD, TW, EPSILON
from research.preprocessing import extract_features_sequence, RanSMAPScaler
from research.model import build_ransmap_model


def find_mix_executions(mix_dir: Path) -> List[Tuple[Path, str]]:
    """Returns (path, workload_combination_name)"""
    results = []
    if not mix_dir.exists():
        raise FileNotFoundError(f"Mix directory not found: {mix_dir}")

    # mix/i3-gen12/ddr4-2133-16g/<combo_name>/<exec_folder>
    for root, dirs, files in Path(mix_dir).walk():
        if "ata_write.csv" in files:
            combo_name = root.parent.name
            results.append((root, combo_name))
    return results


def _extract_worker(item):
    p_str, combo = item
    feats = extract_features_sequence(Path(p_str), td=TD, tw=TW, epsilon=EPSILON)
    return feats, combo


def evaluate_mix(model_dir: Path):
    meta = json.loads((model_dir / "meta.json").read_text())
    mode = meta["mode"]
    cols = meta["feature_indices"]

    print(f"[Mix Eval] Scanning {MIX_DIR}...")
    execs = find_mix_executions(MIX_DIR)
    print(f"[Mix Eval] Found {len(execs)} simultaneous workload executions.")

    cache_x = PROCESSED_DIR / "mix_X.npy"
    cache_meta = PROCESSED_DIR / "mix_meta.json"

    if cache_x.exists() and cache_meta.exists():
        X = np.load(cache_x)
        combos = json.loads(cache_meta.read_text())
    else:
        tasks = [(str(p), combo) for p, combo in execs]
        with ProcessPoolExecutor(max_workers=4) as executor:
            res = list(executor.map(_extract_worker, tasks, chunksize=10))
        X = np.stack([r[0] for r in res]).astype(np.float32)
        combos = [r[1] for r in res]
        np.save(cache_x, X)
        cache_meta.write_text(json.dumps(combos))

    scaler = RanSMAPScaler(np.array(meta["mean"]), np.array(meta["std"]), cols=cols)
    X_scaled = scaler.transform(X)

    model = build_ransmap_model(n_steps=N_STEPS, n_features=len(cols), n_classes=len(meta["names"]))
    model.load_weights(model_dir / "model.weights.h5")

    probs = model.predict(X_scaled, verbose=0)
    if mode == "binary":
        preds = np.argmax(probs, axis=-1)
        detected = (preds == 1).astype(int)
    else:
        preds = np.argmax(probs, axis=-1)
        pred_names = [meta["names"][p] for p in preds]
        detected = [1 if name in ["Conti", "Darkside", "LockBit", "REvil", "Ryuk", "WannaCry"] else 0 for name in pred_names]

    df = pd.DataFrame({"workload": combos, "detected": detected})
    print("\n=======================================================")
    print("RanSMAP Simultaneous Workload Detection Recall (Paper Section 6.5)")
    print("-------------------------------------------------------")

    for combo, sub in df.groupby("workload"):
        recall = sub["detected"].mean()
        print(f"Workload: {combo:<35s} -> Recall: {recall:.2f} ({recall * 100:.1f}%) [n={len(sub)}]")

    overall_recall = df["detected"].mean()
    print("-------------------------------------------------------")
    print(f"Overall Mixed Recall: {overall_recall:.4f} ({overall_recall * 100:.2f}%)")
    print("=======================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate on mix/ simultaneous dataset")
    parser.add_argument("--model-dir", type=str, default=str(SAVED_MODELS_DIR / "baseline_binary"))
    args = parser.parse_args()
    evaluate_mix(Path(args.model_dir))


if __name__ == "__main__":
    main()
