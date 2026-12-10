"""
RanSMAP Model Predictor & Inference Service
Loads neural network weights and runs predictions using the research preprocessing pipeline.
"""
import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

from backend.config import ACTIVE_MODEL_DIR, NOVELTY_ENABLED, XAI_ENABLED
from research.config import N_STEPS, N_FEATURES
from research.preprocessing import extract_features_sequence, RanSMAPScaler

logger = logging.getLogger(__name__)


class PredictorEngine:
    def __init__(
        self,
        model_dir: Optional[Path] = None,
        version: Optional[Dict[str, Any]] = None,
    ):
        if model_dir is None or version is None:
            from backend.model_registry import resolve_active_model

            resolved_dir, resolved_version = resolve_active_model()
            model_dir = model_dir or resolved_dir
            version = version if version is not None else resolved_version
        self.model_dir = Path(model_dir)
        self.version = version or {}
        self.version_id = self.version.get("id")
        self.version_label = self.version.get("version_label")
        self.lock = threading.Lock()
        self.model = None
        self.scaler = None
        self.meta = {}
        self.class_names = []
        self.mode = "binary"
        self._load_artifacts()

    def _load_artifacts(self):
        meta_file = self.model_dir / "meta.json"
        weights_file = self.model_dir / "model.weights.h5"

        if not meta_file.exists() or not weights_file.exists():
            raise FileNotFoundError(
                f"Model artifacts not found in {self.model_dir}. Please run research/train.py or ensure saved_models/ has artifacts."
            )

        self.meta = json.loads(meta_file.read_text())
        self.class_names = self.meta.get("names", ["benign", "ransomware"])
        self.mode = self.meta.get("mode", "binary")

        # Setup Scaler
        mean = np.array(self.meta["mean"], dtype=np.float64)
        std = np.array(self.meta["std"], dtype=np.float64)
        cols = self.meta.get("feature_indices", list(range(len(mean))))
        self.scaler = RanSMAPScaler(mean, std, cols=cols)

        # Build and load model. Import TensorFlow/Keras only when detection is
        # actually requested so the API and frontend can start independently.
        from research.model import build_ransmap_model

        n_classes = len(self.class_names)
        self.model = build_ransmap_model(
            n_steps=N_STEPS,
            n_features=len(cols),
            n_classes=n_classes
        )
        self.model.load_weights(weights_file)
        print(f"[Predictor] Loaded model from {self.model_dir} ({self.mode}, {n_classes} classes).")

    def predict_execution(self, exec_dir: Path) -> Dict[str, Any]:
        """Runs the research preprocessing pipeline and evaluates via 1D-CNN + LSTM."""
        # 1. Feature extraction using exact research paper algorithms
        feats = extract_features_sequence(exec_dir)  # Shape: (300, 23)

        # 2. Scale features
        scaled = self.scaler.transform(feats[None])  # Shape: (1, 300, 23)

        # 3. Predict and explain thread-safely
        explanation = None
        novelty = None
        with self.lock:
            probs = self.model.predict(scaled, verbose=0)[0]
            if XAI_ENABLED:
                try:
                    from backend.xai import explain_prediction

                    explanation = explain_prediction(
                        model=self.model,
                        scaled=scaled,
                        raw_features=feats,
                        meta=self.meta,
                        cols=self.scaler.cols,
                        class_names=self.class_names,
                        probs=probs,
                        verdict="ransomware" if (len(probs) > 1 and probs[1] >= 0.5) else "benign",
                    )
                except Exception:
                    logger.exception("Explainability analysis failed; continuing with prediction")
            if NOVELTY_ENABLED:
                try:
                    from backend.xai import analyse_unknown_pattern

                    novelty = analyse_unknown_pattern(
                        scaled=scaled,
                        raw_features=feats,
                        probs=probs,
                        class_names=self.class_names,
                        cols=self.scaler.cols,
                    )
                except Exception:
                    logger.exception("Unknown-pattern analysis failed; continuing with prediction")

        # 4. Compute verdicts and class probabilities
        class_probs = {name: float(p) for name, p in zip(self.class_names, probs)}

        if self.mode == "binary":
            # Index 1 is ransomware
            ransomware_prob = float(probs[1]) if len(probs) > 1 else 0.0
            verdict = "ransomware" if ransomware_prob >= 0.5 else "benign"
            confidence = ransomware_prob if verdict == "ransomware" else float(probs[0])
        else:
            top_idx = int(np.argmax(probs))
            top_class = self.class_names[top_idx]
            verdict = "benign" if top_class in ["AESCrypt", "Firefox", "Idle", "Office", "SDelete", "Zip"] else "ransomware"
            confidence = float(probs[top_idx])

        # 5. Extract timeline data
        t_arr = np.round(np.arange(300) * 0.1, 1).tolist()
        tput_r_mb = np.round(feats[:, 0] / (1024.0 * 1024.0), 3).tolist()
        tput_w_mb = np.round(feats[:, 1] / (1024.0 * 1024.0), 3).tolist()
        ent_s = np.round(feats[:, 4] * 8.0, 3).tolist()  # Scale to bits/byte (0..8)
        ent_m = np.round(feats[:, 5] * 8.0, 3).tolist()

        # 6. Summary metrics
        total_4k = int(np.sum(feats[:, 7:11]))
        total_2m = int(np.sum(feats[:, 11:15]))
        total_mmio = int(np.sum(feats[:, 15:19]))

        return {
            "model_id": self.version_label or self.model_dir.name,
            "model_version_id": self.version_id,
            "model_version_label": self.version_label,
            "verdict": verdict,
            "probability": round(confidence, 4),
            "class_probs": class_probs,
            "timeline": {
                "t": t_arr,
                "throughput_r_mb": tput_r_mb,
                "throughput_w_mb": tput_w_mb,
                "entropy_storage": ent_s,
                "entropy_memory": ent_m
            },
            "summary": {
                "peak_write_mb": round(float(np.max(tput_w_mb)), 2),
                "peak_storage_entropy": round(float(np.max(ent_s)), 2),
                "peak_memory_entropy": round(float(np.max(ent_m)), 2),
                "total_4kb_pages": total_4k,
                "total_2mb_pages": total_2m,
                "total_mmio_pages": total_mmio
            },
            "explanation": explanation,
            "novelty": novelty,
            "_feats": feats,
            "_scaled": scaled,
        }

    def explain_with_shap(
        self,
        scaled: np.ndarray,
        raw_feats: np.ndarray,
        baseline_scaled: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Thread-safely evaluates genuine KernelSHAP attributions across all 23 paper features."""
        from backend.shap_engine import compute_kernel_shap_attributions

        with self.lock:
            return compute_kernel_shap_attributions(
                model=self.model,
                scaled_x=scaled,
                raw_sequence=raw_feats,
                baseline_scaled=baseline_scaled,
                n_features=len(self.scaler.cols),
            )


# Tensor cache for fast on-demand SHAP explanations
_SCAN_TENSOR_CACHE: Dict[int, Dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()


def cache_scan_tensors(scan_id: int, feats: np.ndarray, scaled: np.ndarray) -> None:
    with _CACHE_LOCK:
        if len(_SCAN_TENSOR_CACHE) >= 64:
            oldest = next(iter(_SCAN_TENSOR_CACHE))
            _SCAN_TENSOR_CACHE.pop(oldest, None)
        _SCAN_TENSOR_CACHE[int(scan_id)] = {
            "feats": feats,
            "scaled": scaled,
            "timestamp": time.time(),
        }


def get_cached_scan_tensors(scan_id: int) -> Optional[Dict[str, Any]]:
    with _CACHE_LOCK:
        return _SCAN_TENSOR_CACHE.get(int(scan_id))


# Global lazy-loaded predictor instance
_predictor: Optional[PredictorEngine] = None
_init_lock = threading.Lock()


def get_predictor() -> PredictorEngine:
    global _predictor
    with _init_lock:
        if _predictor is None:
            _predictor = PredictorEngine()
    return _predictor


def reload_predictor(
    model_dir: Optional[Path] = None,
    version: Optional[Dict[str, Any]] = None,
) -> PredictorEngine:
    """Loads a new model and atomically swaps it in.

    The previous PredictorEngine object remains valid for requests that already
    hold a reference to it, so an in-flight scan is not corrupted by activation.
    """
    global _predictor
    with _init_lock:
        candidate = PredictorEngine(model_dir=model_dir, version=version)
        candidate.version = version or candidate.version
        candidate.version_id = candidate.version.get("id")
        candidate.version_label = candidate.version.get("version_label")
        _predictor = candidate
        return candidate
