"""Explainable AI and unknown-pattern analysis for RanSMAP detections.

Attributions are computed with gradient saliency against the ransomware risk
output. A deterministic deviation heuristic is used when gradients are
unavailable. The module intentionally has no TensorFlow import at module load.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from backend.config import NOVELTY_THRESHOLD
from research.features import FEATURE_NAMES, LOG_MASK

logger = logging.getLogger(__name__)

RANSOMWARE_NAMES = {"conti", "darkside", "lockbit", "revil", "ryuk", "wannacry", "ransomware"}
ENTROPY_INDICES = {4, 5, 6}
THROUGHPUT_INDICES = {0, 1}

FEATURE_LABELS = {
    "T_s_r": ("Storage read throughput", "Storage", "MB/s"),
    "T_s_w": ("Storage write throughput", "Storage", "MB/s"),
    "V_s_r": ("Read LBA variance", "Storage", "LBA²"),
    "V_s_w": ("Write LBA variance", "Storage", "LBA²"),
    "H_s_w": ("Storage write entropy", "Storage", "bits/byte"),
    "H_m_w": ("Memory write entropy", "Memory", "bits/byte"),
    "H_m_rw": ("Memory read/write entropy", "Memory", "bits/byte"),
    "V_m_r": ("Memory read GPA variance", "Memory", "GPA²"),
    "V_m_w": ("Memory write GPA variance", "Memory", "GPA²"),
    "V_m_rw": ("Memory R/W GPA variance", "Memory", "GPA²"),
    "V_m_x": ("Memory execute GPA variance", "Memory", "GPA²"),
}

FEATURE_DESCRIPTIONS = {
    "T_s_r": "Average bytes read from storage in each 100 ms window.",
    "T_s_w": "Average bytes written to storage in each 100 ms window.",
    "V_s_r": "Spread of storage read block addresses. Large values indicate scattered I/O.",
    "V_s_w": "Spread of storage write block addresses. Mass overwrite/encryption tends to widen this.",
    "H_s_w": "Shannon entropy of written storage sectors. Values near 8 bits/byte look encrypted.",
    "H_m_w": "Shannon entropy of written guest-memory pages.",
    "H_m_rw": "Shannon entropy of pages that are both read and written.",
    "V_m_r": "Spread of guest physical addresses for memory reads.",
    "V_m_w": "Spread of guest physical addresses for memory writes.",
    "V_m_rw": "Spread of guest physical addresses for read/write pages.",
    "V_m_x": "Spread of guest physical addresses for executed pages.",
}

OP_LABELS = {"r": "read", "w": "write", "rw": "read/write", "x": "execute"}
PAGE_LABELS = {"4KB": "4 KiB", "2MB": "2 MiB", "MMIO": "MMIO"}


def _feature_meta(key: str) -> Dict[str, str]:
    if key in FEATURE_LABELS:
        label, group, unit = FEATURE_LABELS[key]
        return {
            "label": label,
            "group": group,
            "unit": unit,
            "description": FEATURE_DESCRIPTIONS.get(key, ""),
        }
    if key.startswith("C_"):
        _, page, op = key.split("_", 2)
        return {
            "label": f"{PAGE_LABELS.get(page, page)} page {OP_LABELS.get(op, op)} count",
            "group": "Memory pages",
            "unit": "pages/0.1s",
            "description": f"Number of {PAGE_LABELS.get(page, page)} pages touched by {OP_LABELS.get(op, op)} operations per window.",
        }
    return {"label": key, "group": "Other", "unit": "", "description": ""}


def _baseline_value(index: int, meta: Dict[str, Any]) -> float:
    mean = np.asarray(meta.get("mean", []), dtype=np.float64)
    if index >= len(mean):
        return 0.0
    value = float(mean[index])
    if LOG_MASK[index]:
        value = float(np.expm1(value))
    if index in ENTROPY_INDICES:
        value *= 8.0
    elif index in THROUGHPUT_INDICES:
        value /= 1024.0 * 1024.0
    return value


def _display_value(index: int, raw: np.ndarray) -> float:
    value = float(np.mean(raw)) if raw.size else 0.0
    if index in ENTROPY_INDICES:
        value *= 8.0
    elif index in THROUGHPUT_INDICES:
        value /= 1024.0 * 1024.0
    return value


def _display_peak(index: int, raw: np.ndarray) -> float:
    value = float(np.max(raw)) if raw.size else 0.0
    if index in ENTROPY_INDICES:
        value *= 8.0
    elif index in THROUGHPUT_INDICES:
        value /= 1024.0 * 1024.0
    return value


def _gradient_saliency(
    model: Any,
    scaled: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
) -> Optional[Dict[str, np.ndarray]]:
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.debug("TensorFlow unavailable for XAI gradients: %s", exc)
        return None

    risk_indices = [
        index
        for index, name in enumerate(class_names)
        if str(name).lower() in RANSOMWARE_NAMES
    ]
    if not risk_indices:
        risk_indices = [int(np.argmax(probs))]

    try:
        x = tf.convert_to_tensor(scaled, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x)
            predictions = model(x, training=False)
            if len(risk_indices) == 1:
                target = predictions[:, risk_indices[0]]
            else:
                target = tf.reduce_sum(tf.gather(predictions, risk_indices, axis=1), axis=1)
        gradients = tape.gradient(target, x)
        if gradients is None:
            return None
        grad = np.asarray(gradients[0], dtype=np.float64)
        scaled_2d = np.asarray(scaled[0], dtype=np.float64)
        if not np.isfinite(grad).any():
            return None
        signed = np.mean(grad * scaled_2d, axis=0)
        importance = np.mean(np.abs(grad), axis=0)
        timeline = np.mean(np.abs(grad), axis=1)
        return {"importance": importance, "signed": signed, "timeline": timeline}
    except Exception as exc:
        logger.warning("Gradient explanation failed, using deviation fallback: %s", exc)
        return None


def _normalise(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    total = float(np.sum(values))
    if total <= 1e-12:
        return np.zeros_like(values)
    return values / total


def _fmt(value: float, unit: str) -> str:
    if unit == "MB/s" and abs(value) < 0.01:
        return f"{value * 1024.0:.1f} KB/s"
    if unit == "bits/byte":
        return f"{value:.2f} {unit}"
    if abs(value) >= 1_000_000:
        return f"{value:.3g} {unit}"
    return f"{value:.2f} {unit}"


def _signal_reasons(raw_features: np.ndarray, cols: Sequence[int]) -> List[Dict[str, Any]]:
    """Threshold-driven reasons keep explanations grounded in security semantics."""
    positions = {int(feature_index): position for position, feature_index in enumerate(cols)}

    def column(index: int) -> Optional[np.ndarray]:
        position = positions.get(index)
        return raw_features[:, position] if position is not None else None

    reasons: List[Dict[str, Any]] = []
    storage_entropy = column(4)
    memory_entropy = column(5)
    write_throughput = column(1)

    if storage_entropy is not None:
        values = storage_entropy * 8.0
        high_fraction = float(np.mean(values >= 7.2))
        peak = float(np.max(values))
        if high_fraction >= 0.05:
            reasons.append({
                "severity": "high" if high_fraction >= 0.15 else "medium",
                "title": "Sustained high-entropy storage writes",
                "detail": (
                    f"{high_fraction * 100:.1f}% of time windows wrote near-maximum entropy data "
                    f"(peak {peak:.2f} bits/byte). This is characteristic of encrypted file output."
                ),
                "feature": "H_s_w",
                "value": round(peak, 4),
            })
        elif peak >= 7.5:
            reasons.append({
                "severity": "info",
                "title": "Brief high-entropy burst",
                "detail": (
                    f"Storage entropy touched {peak:.2f} bits/byte in at least one window, but only "
                    f"{high_fraction * 100:.1f}% of windows were near-maximum. A brief burst alone is weak evidence."
                ),
                "feature": "H_s_w",
                "value": round(peak, 4),
            })

    if memory_entropy is not None:
        values = memory_entropy * 8.0
        high_fraction = float(np.mean(values >= 7.0))
        peak = float(np.max(values))
        if high_fraction >= 0.05:
            reasons.append({
                "severity": "high" if high_fraction >= 0.2 else "medium",
                "title": "Encrypted-looking memory writes",
                "detail": (
                    f"{high_fraction * 100:.1f}% of windows show memory write entropy at or above "
                    f"7 bits/byte (peak {peak:.2f}). In-place encryption often produces this pattern."
                ),
                "feature": "H_m_w",
                "value": round(peak, 4),
            })

    if write_throughput is not None:
        values = write_throughput / (1024.0 * 1024.0)
        high_fraction = float(np.mean(values >= 1.0))
        peak = float(np.max(values))
        if high_fraction >= 0.1:
            reasons.append({
                "severity": "high" if peak >= 50 else "medium",
                "title": "Sustained storage write burst",
                "detail": (
                    f"Write throughput exceeded 1 MB/s in {high_fraction * 100:.1f}% of windows "
                    f"(peak {peak:.2f} MB/s). Bulk rewriting is consistent with encryption."
                ),
                "feature": "T_s_w",
                "value": round(peak, 4),
            })
    return reasons


def _reason_text(
    key: str,
    value: float,
    peak: float,
    baseline: float,
    z_mean: float,
    supports_risk: bool,
) -> tuple[str, str, str]:
    """Returns (severity, title, detail) for a feature."""
    severity = "high" if abs(z_mean) >= 3.0 else ("medium" if abs(z_mean) >= 1.5 else "info")
    meta = _feature_meta(key)
    label = meta["label"]
    unit = meta["unit"]

    if key == "H_s_w":
        if peak >= 7.2 and supports_risk:
            return (
                "high",
                "High-entropy storage write window",
                f"Storage write entropy reached {_fmt(peak, unit)}. Sustained high-entropy writes are a strong encryption indicator.",
            )
        if not supports_risk:
            return (
                "info",
                "Storage writes stayed compressible",
                f"Storage write entropy peaked at {_fmt(peak, unit)}, below encrypted-output levels.",
            )
    if key in {"H_m_w", "H_m_rw"}:
        if peak >= 7.0 and supports_risk:
            return (
                "high",
                "High-entropy memory write window",
                f"{label} reached {_fmt(peak, unit)}. High-entropy memory writes can indicate in-place encryption.",
            )
        if not supports_risk:
            return (
                "info",
                "Memory activity stayed low-entropy",
                f"{label} peaked at {_fmt(peak, unit)}, consistent with normal application memory.",
            )
    if key == "T_s_w":
        if peak >= 1.0 and supports_risk:
            return (
                "high" if peak >= 10 else "medium",
                "Sustained storage write burst",
                f"Write throughput peaked at {_fmt(peak, unit)} against a training baseline of {_fmt(baseline, unit)}. "
                "Bulk file rewriting is consistent with encryption.",
            )
        return (
            "info",
            "No bulk write burst",
            f"Peak write throughput was {_fmt(peak, unit)}, below the bulk-rewrite range.",
        )
    if key == "T_s_r":
        if abs(z_mean) >= 2.0 and supports_risk:
            return (
                "medium",
                "Unusual storage read volume",
                f"Read throughput of {_fmt(value, unit)} differs sharply from the learned baseline ({_fmt(baseline, unit)}).",
            )
        return ("info", "Normal storage read volume", f"Read throughput averaged {_fmt(value, unit)}.")
    if key in {"V_s_w", "V_s_r"}:
        if abs(z_mean) >= 1.5 or supports_risk:
            return (
                "medium" if abs(z_mean) >= 1.5 else "info",
                "Storage address churn",
                f"{label} was {_fmt(value, unit)} versus a baseline of {_fmt(baseline, unit)}. "
                "Wide address churn can indicate mass file traversal or overwrite.",
            )
        return ("info", "Storage addresses remained stable", f"{label} was close to the learned baseline.")
    if key.startswith("C_") and key.endswith("_w"):
        if abs(z_mean) >= 2.0 or supports_risk:
            return (
                "medium" if abs(z_mean) >= 2.0 else "info",
                "Memory page write activity",
                f"{label} averaged {value:.1f} {unit}, against a learned baseline of {baseline:.1f} {unit}.",
            )
        return ("info", "Memory page writes within baseline", f"{label} averaged {value:.1f} {unit}.")
    if key.startswith("C_"):
        if abs(z_mean) >= 2.0 or supports_risk:
            return (
                "medium" if abs(z_mean) >= 2.0 else "info",
                "Memory page activity shifted",
                f"{label} averaged {value:.1f} {unit} (baseline {baseline:.1f} {unit}).",
            )
    if key.startswith("V_m_"):
        if abs(z_mean) >= 1.5 or supports_risk:
            return (
                "medium" if abs(z_mean) >= 1.5 else "info",
                "Memory address churn",
                f"{label} was {_fmt(value, unit)} (baseline {_fmt(baseline, unit)}).",
            )
        return ("info", "Memory addresses remained stable", f"{label} was close to the learned baseline.")

    direction = "above" if value >= baseline else "below"
    return (
        severity,
        label,
        f"{label} averaged {_fmt(value, unit)}, {direction} the training baseline of {_fmt(baseline, unit)}.",
    )



def _summary_text(
    verdict: str,
    probability: float,
    top_features: List[Dict[str, Any]],
    reasons: List[Dict[str, Any]],
) -> str:
    risk_pct = probability * 100.0
    strongest = ", ".join(feature["label"] for feature in top_features[:3])
    high_reasons = [reason for reason in reasons if reason["severity"] == "high"]
    if verdict == "ransomware":
        base = (
            f"The model assigned a {risk_pct:.1f}% ransomware risk. The strongest behavioral "
            f"evidence came from {strongest or 'the learned temporal pattern'}."
        )
        if high_reasons:
            base += " " + high_reasons[0]["detail"]
        return base
    base = (
        f"The model assigned only a {risk_pct:.1f}% ransomware risk. The trace did not show the "
        "sustained high-entropy, high-churn combination the detector associates with encryption."
    )
    if strongest:
        base += f" Most influential features were {strongest}."
    return base


def explain_prediction(
    model: Any,
    scaled: np.ndarray,
    raw_features: np.ndarray,
    meta: Dict[str, Any],
    cols: Sequence[int],
    class_names: Sequence[str],
    probs: np.ndarray,
    verdict: str,
) -> Optional[Dict[str, Any]]:
    scaled = np.asarray(scaled, dtype=np.float64)
    raw_features = np.asarray(raw_features, dtype=np.float64)
    if scaled.ndim == 3:
        scaled = scaled[0]
    if scaled.ndim != 2 or raw_features.ndim != 2:
        return None

    gradient = _gradient_saliency(model, scaled[None, ...], probs, class_names)
    if gradient:
        method = "gradient_saliency"
        importance = gradient["importance"]
        signed = gradient["signed"]
        timeline = gradient["timeline"]
    else:
        method = "deviation_heuristic"
        importance = np.mean(np.abs(scaled), axis=0)
        signed = np.mean(scaled, axis=0)
        timeline = np.mean(np.abs(scaled), axis=1)

    importance_norm = _normalise(importance)
    if float(np.sum(importance_norm)) == 0.0:
        importance_norm = np.full(len(cols), 1.0 / max(len(cols), 1))
    timeline_norm = np.nan_to_num(timeline, nan=0.0, posinf=0.0, neginf=0.0)
    if timeline_norm.size and float(np.max(timeline_norm)) > 0:
        timeline_norm = timeline_norm / float(np.max(timeline_norm))
    else:
        timeline_norm = np.zeros(300)

    attributions: List[Dict[str, Any]] = []
    for position, feature_index in enumerate(cols):
        key = FEATURE_NAMES[feature_index]
        meta_info = _feature_meta(key)
        raw = raw_features[:, feature_index]
        value = _display_value(feature_index, raw)
        peak = _display_peak(feature_index, raw)
        baseline = _baseline_value(feature_index, meta)
        contribution = float(signed[position]) if position < len(signed) else 0.0
        direction = "increases risk" if contribution >= 0 else "decreases risk"
        attributions.append({
            "key": key,
            "label": meta_info["label"],
            "group": meta_info["group"],
            "importance_pct": round(float(importance_norm[position]) * 100.0, 2),
            "contribution": round(contribution, 6),
            "direction": direction,
            "value": round(value, 4),
            "baseline": round(baseline, 4),
            "unit": meta_info["unit"],
            "description": meta_info["description"],
            "_peak": peak,
            "_z": float(np.mean(scaled[:, position])),
        })

    attributions.sort(key=lambda item: item["importance_pct"], reverse=True)

    reasons: List[Dict[str, Any]] = []
    protective: List[Dict[str, Any]] = []
    for item in attributions[:8]:
        severity, title, detail = _reason_text(
            item["key"],
            item["value"],
            item["_peak"],
            item["baseline"],
            item["_z"],
            supports_risk=item["direction"] == "increases risk",
        )
        reason = {
            "severity": severity,
            "title": title,
            "detail": detail,
            "feature": item["key"],
            "value": round(item["_peak"], 4),
        }
        if item["direction"] == "increases risk":
            reasons.append(reason)
        else:
            protective.append(reason)

    if verdict == "benign":
        reasons, protective = protective + reasons, reasons
    if verdict == "ransomware":
        signal_reasons = _signal_reasons(raw_features, cols)
        seen_titles = {reason["title"] for reason in signal_reasons}
        reasons = signal_reasons + [reason for reason in reasons if reason["title"] not in seen_titles]
    if not reasons:
        reasons.append({
            "severity": "info",
            "title": "No single dominant signal",
            "detail": "The model's decision came from the combined 300-window behavioral sequence rather than one extreme feature.",
            "feature": None,
            "value": None,
        })

    clean_attributions = [
        {key: value for key, value in item.items() if not key.startswith("_")}
        for item in attributions
    ]
    return {
        "method": method,
        "target": "ransomware" if any(str(name).lower() in RANSOMWARE_NAMES for name in class_names) else str(class_names[int(np.argmax(probs))]),
        "summary": _summary_text(verdict, float(probs[1] if len(probs) > 1 else probs[0]), attributions[:3], reasons),
        "confidence": round(float(np.max(probs)), 4),
        "top_features": clean_attributions[:6],
        "feature_attributions": clean_attributions,
        "reasons": reasons[:6],
        "protective_factors": protective[:4],
        "timeline_importance": [round(float(v), 4) for v in timeline_norm],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def analyse_unknown_pattern(
    scaled: np.ndarray,
    raw_features: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    cols: Sequence[int],
    threshold: int = NOVELTY_THRESHOLD,
) -> Dict[str, Any]:
    scaled = np.asarray(scaled, dtype=np.float64)
    raw = np.asarray(raw_features, dtype=np.float64)
    if scaled.ndim == 3:
        scaled = scaled[0]
    if scaled.ndim != 2:
        return {
            "score": 0.0,
            "detected": False,
            "label": "No analysis",
            "summary": "Could not evaluate unknown patterns for this trace.",
            "classification": "unavailable",
            "model_uncertainty": 0.0,
            "ood_feature_count": 0,
            "ood_features": [],
            "signals": [],
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }

    abs_scaled = np.abs(scaled)
    channel_deviation = np.mean(abs_scaled, axis=0)
    channel_extreme = np.max(abs_scaled, axis=0)
    p95 = float(np.percentile(abs_scaled, 95))
    max_deviation = float(np.max(channel_extreme))
    mean_abs = float(np.mean(abs_scaled))

    ood_positions = [
        position
        for position in range(scaled.shape[1])
        if channel_deviation[position] >= 3.0 or channel_extreme[position] >= 6.0
    ]
    ood_features = [FEATURE_NAMES[cols[pos]] for pos in ood_positions]

    probabilities = np.asarray(probs, dtype=np.float64)
    probabilities = np.clip(probabilities, 1e-9, 1.0)
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    entropy_norm = entropy / np.log(max(len(probabilities), 2))
    sorted_probs = np.sort(probabilities)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0
    uncertainty = float(np.clip(entropy_norm, 0.0, 1.0))
    low_margin = float(np.clip(1.0 - margin / 0.5, 0.0, 1.0))

    # Encryption-like telemetry independent of model confidence.
    storage_entropy_peak = float(np.max(raw[:, 4]) * 8.0) if raw.shape[1] > 4 else 0.0
    memory_entropy_peak = float(np.max(raw[:, 5]) * 8.0) if raw.shape[1] > 5 else 0.0
    write_peak_mb = float(np.max(raw[:, 1]) / (1024 * 1024)) if raw.shape[1] > 1 else 0.0
    encryption_like = storage_entropy_peak >= 7.2 and (memory_entropy_peak >= 6.8 or write_peak_mb >= 1.0)

    ood_component = float(np.clip((p95 - 2.5) / 5.5, 0.0, 1.0))
    extreme_component = float(np.clip((max_deviation - 4.0) / 10.0, 0.0, 1.0))
    novel_channel_component = float(np.clip(len(ood_positions) / 6.0, 0.0, 1.0))
    encryption_component = 1.0 if encryption_like else 0.0

    score = 100.0 * (
        0.28 * ood_component
        + 0.14 * extreme_component
        + 0.20 * uncertainty
        + 0.10 * low_margin
        + 0.13 * novel_channel_component
        + 0.15 * encryption_component
    )
    score = float(np.clip(score, 0.0, 100.0))

    verdict = "ransomware" if probabilities[1] >= 0.5 else "benign" if len(probabilities) > 1 else str(class_names[int(np.argmax(probabilities))])
    detected = score >= threshold
    if detected and verdict == "ransomware":
        classification = "known_threat_with_novel_traits"
        label = "Novel characteristics in a detected threat"
        summary = (
            f"The trace is classified as ransomware, but {score:.0f}/100 of its telemetry lies outside "
            "the patterns the current model was trained on. Treat it as a potentially new variant."
        )
    elif detected and verdict == "benign":
        classification = "unrecognized_suspicious"
        label = "Unrecognized suspicious pattern"
        summary = (
            f"The current model calls this benign, but the novelty score is {score:.0f}/100. "
            "Unseen out-of-distribution behavior and encryption-like signals warrant analyst review."
        )
    elif uncertainty >= 0.55 and margin < 0.35:
        classification = "low_confidence"
        label = "Low-confidence classification"
        summary = (
            f"The classification is uncertain (normalized entropy {entropy_norm:.2f}). "
            "The trace does not match a known profile strongly enough for high assurance."
        )
    else:
        classification = "known_pattern"
        label = "No unknown-pattern signal"
        summary = (
            f"Telemetry is consistent with patterns represented in the training distribution "
            f"(novelty score {score:.0f}/100)."
        )

    signals = [
        {
            "name": "Out-of-distribution telemetry",
            "value": round(float(mean_abs), 3),
            "threshold": 2.5,
            "severity": "high" if mean_abs >= 3.5 else ("medium" if mean_abs >= 2.0 else "info"),
            "description": "Average absolute standardized deviation across all 23 behavior channels.",
        },
        {
            "name": "Model uncertainty",
            "value": round(uncertainty, 3),
            "threshold": 0.55,
            "severity": "high" if uncertainty >= 0.7 else ("medium" if uncertainty >= 0.55 else "info"),
            "description": "Normalized entropy of the model's class probability distribution.",
        },
        {
            "name": "Prediction margin",
            "value": round(margin, 3),
            "threshold": 0.35,
            "severity": "high" if margin < 0.15 else ("medium" if margin < 0.35 else "info"),
            "description": "Difference between the top two class probabilities.",
        },
        {
            "name": "Novel behavior channels",
            "value": float(len(ood_positions)),
            "threshold": 2.0,
            "severity": "high" if len(ood_positions) >= 4 else ("medium" if len(ood_positions) >= 2 else "info"),
            "description": "Number of behavioral features with sustained deviations beyond 3 standard deviations.",
        },
        {
            "name": "Encryption-like telemetry",
            "value": round(storage_entropy_peak, 2),
            "threshold": 7.2,
            "severity": "high" if encryption_like else "info",
            "description": "Combination of near-maximum storage entropy with high memory entropy or write volume.",
        },
    ]

    return {
        "score": round(score, 1),
        "detected": bool(detected),
        "label": label,
        "summary": summary,
        "classification": classification,
        "model_uncertainty": round(uncertainty, 4),
        "ood_feature_count": len(ood_positions),
        "ood_features": ood_features[:12],
        "signals": signals,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
