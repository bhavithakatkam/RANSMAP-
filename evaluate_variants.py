"""
RanSMAP Ransomware Variants Evaluation Script
Evaluates baseline model on variants/ dataset (Paper Section 6.4 & Table 6).
Measures detection recall across 7 Conti variants (2020 - 2023).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from research.config import VARIANTS_DIR, PROCESSED_DIR, SAVED_MODELS_DIR, N_STEPS, TD, TW, EPSILON
from research.preprocessing import extract_features_sequence, RanSMAPScaler
from research.model import build_ransmap_model


def find_variant_executions(variants_dir: Path) -> List[Tuple[Path, str]]:
    """Returns (path, variant_name)"""
    results = []
    if not variants_dir.exists():
        raise FileNotFoundError(f"Variants directory not found: {variants_dir}")

    # variants/i3-gen12/ddr4-2133-16g/<variant_name>/<exec_folder>
    for root, dirs, files in Path(variants_dir).walk():
        if "ata_write.csv" in files:
            variant_name = root.parent.name
            results.append((root, variant_name))
    return results


def _extract_worker(item):
    p_str, var = item
    feats = extract_features_sequence(Path(p_str), td=TD, tw=TW, epsilon=EPSILON)
    return feats, var


def evaluate_variants(model_dir: Path):
    meta = json.loads((model_dir / "meta.json").read_text())
    mode = meta["mode"]
    cols = meta["feature_indices"]

    print(f"[Variants Eval] Scanning {VARIANTS_DIR}...")
    execs = find_variant_executions(VARIANTS_DIR)
    print(f"[Variants Eval] Found {len(execs)} variant executions.")

    cache_x = PROCESSED_DIR / "variants_X.npy"
    cache_meta = PROCESSED_DIR / "variants_meta.json"

    if cache_x.exists() and cache_meta.exists():
        X = np.load(cache_x)
        variant_names = json.loads(cache_meta.read_text())
    else:
        tasks = [(str(p), var) for p, var in execs]
        with ProcessPoolExecutor(max_workers=4) as executor:
            res = list(executor.map(_extract_worker, tasks, chunksize=10))
        X = np.stack([r[0] for r in res]).astype(np.float32)
        variant_names = [r[1] for r in res]
        np.save(cache_x, X)
        cache_meta.write_text(json.dumps(variant_names))

    scaler = RanSMAPScaler(np.array(meta["mean"]), np.array(meta["std"]), cols=cols)
    X_scaled = scaler.transform(X)

    model = build_ransmap_model(n_steps=N_STEPS, n_features=len(cols), n_classes=len(meta["names"]))
    model.load_weights(model_dir / "model.weights.h5")

    probs = model.predict(X_scaled, verbose=0)
    if mode == "binary":
        # Positive class index is 1 ("ransomware")
        preds = np.argmax(probs, axis=-1)
        detected = (preds == 1).astype(int)
    else:
        # Detected if predicted any ransomware class
        preds = np.argmax(probs, axis=-1)
        pred_names = [meta["names"][p] for p in preds]
        detected = [1 if name in ["Conti", "Darkside", "LockBit", "REvil", "Ryuk", "WannaCry"] else 0 for name in pred_names]

    df = pd.DataFrame({"variant": variant_names, "detected": detected})
    print("\n=======================================================")
    print("RanSMAP Conti Ransomware Variants Recall (Paper Section 6.4)")
    print("Paper Reported Mean Binary Recall: ~0.55 (55.0%)")
    print("-------------------------------------------------------")

    for var, sub in df.groupby("variant"):
        recall = sub["detected"].mean()
        print(f"Variant: {var:<20s} -> Recall: {recall:.4f} ({recall * 100:.1f}%) [n={len(sub)}]")

    overall_recall = df["detected"].mean()
    print("-------------------------------------------------------")
    print(f"Overall Variants Recall: {overall_recall:.4f} ({overall_recall * 100:.2f}%)")
    print("=======================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate on variants/ dataset")
    parser.add_argument("--model-dir", type=str, default=str(SAVED_MODELS_DIR / "baseline_binary"))
    args = parser.parse_args()
    evaluate_variants(Path(args.model_dir))


if __name__ == "__main__":
    main()
