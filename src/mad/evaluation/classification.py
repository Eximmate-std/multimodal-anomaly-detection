"""Ranking and alert-budget metrics for rare-event anomaly detection."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe_ranking_metrics(
    y_true: np.ndarray, scores: np.ndarray
) -> dict[str, float | int]:
    positives = int(np.sum(y_true))
    result: dict[str, float | int] = {
        "n_rows": int(y_true.size),
        "n_positive": positives,
        "prevalence": float(np.mean(y_true)),
        "average_precision": float("nan"),
        "roc_auc": float("nan"),
    }
    if positives:
        result["average_precision"] = float(average_precision_score(y_true, scores))
    if 0 < positives < y_true.size:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    return result


def _stable_top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Select exactly k highest scores; ties go to earlier input rows."""
    return np.argsort(-scores, kind="stable")[:k]


def evaluate_ranking(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    alert_rate: float = 0.005,
    threshold: float | None = None,
) -> dict[str, float | int]:
    """Evaluate ranking, a fixed score cutoff, and an exact top-k budget.

    A validation-derived scalar threshold is applied unchanged to the evaluated
    partition. All observations tied at the cutoff are included, so the actual
    alert fraction can exceed the nominal validation target.

    Top-k metrics are a separate fixed-capacity diagnostic: exactly ceil(n *
    alert_rate) observations are selected in each evaluated partition. Ties are
    resolved deterministically by input order (earlier rows first).
    """
    y = np.asarray(y_true, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or values.ndim != 1 or y.size != values.size:
        raise ValueError("y_true and scores must be one-dimensional and aligned")
    if y.size == 0 or not np.isfinite(values).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Inputs must be non-empty, finite scores and binary labels")
    if not 0 < alert_rate < 1:
        raise ValueError("alert_rate must be strictly between 0 and 1")
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    result = _safe_ranking_metrics(y, values)
    if threshold is not None:
        predicted = values >= threshold
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        fn = int(np.sum(~predicted & (y == 1)))
        result.update(
            {
                "threshold": float(threshold),
                "alerts": int(np.sum(predicted)),
                "alert_fraction": float(np.mean(predicted)),
                "threshold_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                "threshold_recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            }
        )

    k = max(1, math.ceil(y.size * alert_rate))
    top_indices = _stable_top_k_indices(values, k)
    top_positive = int(np.sum(y[top_indices]))
    result.update(
        {
            "top_k": int(k),
            "top_k_precision": float(top_positive / k),
            "top_k_recall": (
                float(top_positive / result["n_positive"])
                if result["n_positive"]
                else 0.0
            ),
        }
    )
    return result


def validation_threshold(scores: np.ndarray, *, alert_rate: float = 0.005) -> float:
    """Return the kth-largest validation score as a scalar cutoff.

    All ties at this score are included when the cutoff is applied with >=.
    Consequently, the realized validation alert fraction can exceed alert_rate.
    Use evaluate_ranking's top-k metrics when an exact alert capacity is needed.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Validation scores must be a non-empty finite vector")
    if not 0 < alert_rate < 1:
        raise ValueError("alert_rate must be strictly between 0 and 1")
    k = max(1, math.ceil(values.size * alert_rate))
    return float(np.partition(values, values.size - k)[values.size - k])
