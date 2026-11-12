"""Classical, non-neural anomaly detectors and bounded training helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

ModelName = Literal[
    "isolation_forest", "lof", "one_class_svm", "elliptic_envelope"
]


@dataclass(frozen=True)
class DetectorSpec:
    """A detector together with its computational training-sample policy."""

    name: ModelName
    estimator: object
    max_train_rows: int | None


def make_detector(
    name: ModelName,
    *,
    random_state: int = 42,
    lof_neighbors: int = 35,
    lof_max_train_rows: int = 5_000,
    svm_max_train_rows: int = 5_000,
    elliptic_max_train_rows: int = 20_000,
) -> DetectorSpec:
    """Construct a detector; all estimators expose higher scores = more anomalous.

    LOF is configured for novelty detection because validation/test rows are
    unseen at fit time. Kernel One-Class SVM and LOF have bounded fit samples to
    keep the first benchmark computationally tractable.
    """
    if name == "isolation_forest":
        return DetectorSpec(
            name=name,
            estimator=IsolationForest(
                n_estimators=200,
                max_samples="auto",
                contamination="auto",
                random_state=random_state,
                n_jobs=-1,
            ),
            max_train_rows=None,
        )
    if name == "lof":
        return DetectorSpec(
            name=name,
            estimator=LocalOutlierFactor(
                n_neighbors=lof_neighbors,
                novelty=True,
                contamination="auto",
                n_jobs=-1,
            ),
            max_train_rows=lof_max_train_rows,
        )
    if name == "one_class_svm":
        return DetectorSpec(
            name=name,
            estimator=OneClassSVM(
                kernel="rbf",
                gamma="scale",
                nu=0.01,
                cache_size=2_000,
            ),
            max_train_rows=svm_max_train_rows,
        )
    if name == "elliptic_envelope":
        return DetectorSpec(
            name=name,
            estimator=EllipticEnvelope(
                contamination=0.01,
                random_state=random_state,
                support_fraction=None,
            ),
            max_train_rows=elliptic_max_train_rows,
        )
    raise ValueError(f"Unsupported detector: {name}")


def deterministic_subsample(
    X: np.ndarray,
    *,
    max_rows: int | None,
    random_state: int,
) -> np.ndarray:
    """Return all rows or a reproducible uniform subset without replacement."""
    if max_rows is None or X.shape[0] <= max_rows:
        return X
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(X.shape[0], size=max_rows, replace=False))
    return X[indices]


def anomaly_scores(estimator: object, X: np.ndarray) -> np.ndarray:
    """Convert sklearn's normality scores into scores where larger is stranger."""
    if hasattr(estimator, "score_samples"):
        scores = -np.asarray(estimator.score_samples(X), dtype=np.float64)
    elif hasattr(estimator, "decision_function"):
        scores = -np.asarray(estimator.decision_function(X), dtype=np.float64)
    else:
        raise TypeError("Estimator must expose score_samples or decision_function")
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Detector returned non-finite or non-vector anomaly scores")
    return scores
