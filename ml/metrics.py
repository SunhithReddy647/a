"""
AeroVision AI - Comprehensive Metrics Engine (Phase B)
Calculates multi-class classification metrics (Accuracy, Macro/Weighted Precision/Recall/F1),
Per-Class Statistics, Confusion Matrix, and Expected Calibration Error (ECE) according to PRD §12.
"""

from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_probs: Optional[np.ndarray],
    class_names: List[str],
    low_conf_threshold: float = 0.50,
    ece_bins: int = 10
) -> Dict[str, Any]:
    """
    Computes all classification, per-class, and calibration metrics.
    Uses unrounded floats in dictionary; formatting is handled in reports and UI.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    total_samples = len(y_true)

    # Core Global Metrics
    acc = float(accuracy_score(y_true, y_pred))

    # Macro Averages
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    # Weighted Averages
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Per-Class Metrics
    per_class_p, per_class_r, per_class_f1, per_class_supp = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0
    )

    per_class_metrics = []
    for idx, cname in enumerate(class_names):
        per_class_metrics.append({
            "class_index": idx,
            "class_name": cname,
            "precision": float(per_class_p[idx]),
            "recall": float(per_class_r[idx]),
            "f1_score": float(per_class_f1[idx]),
            "support": int(per_class_supp[idx])
        })

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    # Reliability and Confidence Metrics
    low_conf_count = 0
    ece = 0.0
    if y_probs is not None:
        max_probs = np.max(y_probs, axis=1)
        low_conf_count = int(np.sum(max_probs < low_conf_threshold))
        ece = compute_ece(y_true, y_probs, num_bins=ece_bins)

    correct_count = int(np.sum(y_true == y_pred))
    incorrect_count = total_samples - correct_count

    # Misclassification patterns (top confused pairs)
    confused_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true_class": class_names[i],
                    "predicted_class": class_names[j],
                    "count": int(cm[i, j])
                })
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "total_samples": total_samples,
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "low_confidence_predictions": low_conf_count,
        "low_confidence_threshold": low_conf_threshold,
        "ece": float(ece),
        "ece_bins": ece_bins,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "top_misclassifications": confused_pairs[:10]
    }


def compute_ece(y_true: np.ndarray, y_probs: np.ndarray, num_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) with fixed-width probability bins.
    """
    confidences = np.max(y_probs, axis=1)
    predictions = np.argmax(y_probs, axis=1)
    accuracies = predictions == y_true

    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    for i in range(num_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)

