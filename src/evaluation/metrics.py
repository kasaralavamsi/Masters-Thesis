"""
Classification metrics for the comparative study.

Computes the metric suite defined in Chapter 3, Table 3.2. Macro-F1 is the
primary metric for Hypothesis H1 because the corpora are class-imbalanced and
the minority (negative) class is of the greatest operational interest.

Thesis reference: Chapter 3, Section 3.7; Chapter 5, Section 5.3.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.config import LABELS


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Compute the full metric suite for one model run.

    Parameters
    ----------
    y_true : array-like of int
        Gold label ids.
    y_pred : array-like of int
        Predicted label ids.
    y_proba : array-like, optional
        Predicted class probabilities (n_samples, n_classes) for ROC-AUC.

    Returns
    -------
    dict
        accuracy, macro_f1, weighted_f1, per-class precision/recall/f1, and
        (if probabilities supplied) macro one-vs-rest ROC-AUC.
    """
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(LABELS))), zero_division=0
    )
    for i, lab in enumerate(LABELS):
        out[f"precision_{lab}"] = float(prec[i])
        out[f"recall_{lab}"] = float(rec[i])
        out[f"f1_{lab}"] = float(f1[i])

    if y_proba is not None:
        try:
            out["roc_auc_macro_ovr"] = float(
                roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average="macro"
                )
            )
        except ValueError:
            # Occurs if a class is absent from y_true in a tiny sample.
            out["roc_auc_macro_ovr"] = float("nan")
    return out


def confusion(y_true, y_pred) -> np.ndarray:
    """Return the confusion matrix in fixed label order (Chapter 5 error analysis)."""
    return confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))


def text_report(y_true, y_pred) -> str:
    """Human-readable per-class report for logging."""
    return classification_report(
        y_true, y_pred, labels=list(range(len(LABELS))), target_names=LABELS,
        zero_division=0,
    )
