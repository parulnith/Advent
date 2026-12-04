"""Evaluation metrics tailored to multiclass rare-attack intrusion detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    recall_score,
    roc_curve,
)

from .config import BENIGN_LABEL, RARE_ATTACK_CLASSES


def recall_at_fpr(y_true_bin: np.ndarray, scores: np.ndarray, target_fpr: float = 0.001) -> float:
    """Highest recall achievable while keeping false positive rate <= target_fpr."""
    if len(np.unique(y_true_bin)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true_bin, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: list[str],
    in_uniform_test: np.ndarray,
    train_class_counts: dict[str, int],
) -> dict[str, Any]:
    """Compute multiclass, rare-attack, per-class, and realistic binary SOC metrics.

    Args:
        y_true: Integer class indices for the held-out test set.
        y_pred: Predicted integer class indices.
        y_proba: Predicted probabilities aligned to `class_names` (shape [N, C]), or None.
        class_names: Ordered list of class labels corresponding to indices 0..C-1.
        in_uniform_test: Boolean mask marking the realistic-prevalence uniform test slice.
        train_class_counts: Count of each class present in the training slice.
    """
    n_classes = len(class_names)
    all_labels = list(range(n_classes))

    per_class_recall_arr = recall_score(
        y_true, y_pred, labels=all_labels, average=None, zero_division=0.0
    )
    per_class_f1_arr = f1_score(
        y_true, y_pred, labels=all_labels, average=None, zero_division=0.0
    )

    per_class_recall = {
        class_names[i]: float(per_class_recall_arr[i]) for i in range(n_classes)
    }
    per_class_f1 = {
        class_names[i]: float(per_class_f1_arr[i]) for i in range(n_classes)
    }
    per_class_test_support = {
        class_names[i]: int(np.sum(y_true == i)) for i in range(n_classes)
    }

    present_rare = [c for c in RARE_ATTACK_CLASSES if c in per_class_recall]
    rare_macro_recall = (
        float(np.mean([per_class_recall[c] for c in present_rare]))
        if present_rare
        else float("nan")
    )
    rare_macro_f1 = (
        float(np.mean([per_class_f1[c] for c in present_rare]))
        if present_rare
        else float("nan")
    )
    rare_classes_detected = int(
        sum(1 for c in present_rare if per_class_recall[c] >= 0.50)
    )
    rare_classes_blind = int(
        sum(1 for c in present_rare if per_class_recall[c] < 0.05)
    )

    macro_f1 = float(f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0.0))
    macro_recall = float(
        recall_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0.0)
    )
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=all_labels, average="weighted", zero_division=0.0)
    )

    # Realistic SOC binary metrics on the uniform-prevalence held-out slice
    u_mask = np.asarray(in_uniform_test, dtype=bool)
    benign_idx = class_names.index(BENIGN_LABEL)
    y_true_u = y_true[u_mask]
    y_pred_u = y_pred[u_mask]
    y_bin_true = (y_true_u != benign_idx).astype(np.int32)
    y_bin_pred = (y_pred_u != benign_idx).astype(np.int32)

    uniform_accuracy = float(accuracy_score(y_true_u, y_pred_u))
    binary_f1 = float(f1_score(y_bin_true, y_bin_pred, zero_division=0.0))

    binary_pr_auc = float("nan")
    binary_recall_at_01pct_fpr = float("nan")
    binary_recall_at_1pct_fpr = float("nan")
    multiclass_log_loss = float("nan")

    if y_proba is not None:
        p_benign_u = np.clip(y_proba[u_mask, benign_idx].astype(np.float64), 1e-15, 1.0)
        attack_prob_u = 1.0 - p_benign_u
        attack_score_u = -np.log(p_benign_u)
        if len(np.unique(y_bin_true)) == 2:
            binary_pr_auc = float(average_precision_score(y_bin_true, attack_prob_u))
            binary_recall_at_01pct_fpr = recall_at_fpr(y_bin_true, attack_score_u, target_fpr=0.001)
            binary_recall_at_1pct_fpr = recall_at_fpr(y_bin_true, attack_score_u, target_fpr=0.01)
        try:
            proba_clipped = np.clip(y_proba, 1e-7, 1.0)
            proba_clipped = proba_clipped / proba_clipped.sum(axis=1, keepdims=True)
            multiclass_log_loss = float(log_loss(y_true, proba_clipped, labels=all_labels))
        except ValueError:
            multiclass_log_loss = float("nan")

    return {
        "macro_f1": macro_f1,
        "macro_recall": macro_recall,
        "weighted_f1": weighted_f1,
        "uniform_accuracy": uniform_accuracy,
        "rare_macro_recall": rare_macro_recall,
        "rare_macro_f1": rare_macro_f1,
        "rare_classes_detected_ge50pct": rare_classes_detected,
        "rare_classes_blind_lt5pct": rare_classes_blind,
        "binary_f1_uniform": binary_f1,
        "binary_pr_auc_uniform": binary_pr_auc,
        "binary_recall_at_0.1pct_fpr": binary_recall_at_01pct_fpr,
        "binary_recall_at_1pct_fpr": binary_recall_at_1pct_fpr,
        "multiclass_log_loss": multiclass_log_loss,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "per_class_test_support": per_class_test_support,
        "train_class_counts": train_class_counts,
    }
