from __future__ import annotations

import numpy as np

from mad.evaluation.classification import evaluate_ranking, validation_threshold
from mad.models.classical import (
    anomaly_scores,
    deterministic_subsample,
    make_detector,
)


def test_validation_threshold_and_metrics_use_expected_alert_budget() -> None:
    validation_scores = np.arange(100, dtype=float)
    threshold = validation_threshold(validation_scores, alert_rate=0.05)
    assert threshold == 95.0

    y = np.zeros(100, dtype=np.int8)
    y[[95, 96, 97, 98, 99]] = 1
    result = evaluate_ranking(y, validation_scores, threshold=threshold)
    assert result["average_precision"] == 1.0
    assert result["threshold_precision"] == 1.0
    assert result["threshold_recall"] == 1.0
    assert result["alerts"] == 5
    assert result["top_k"] == 1


def test_tied_cutoff_can_exceed_scalar_threshold_alert_target() -> None:
    validation_scores = np.concatenate(
        [np.arange(80, dtype=float), np.full(20, 80.0)]
    )
    threshold = validation_threshold(validation_scores, alert_rate=0.05)
    assert threshold == 80.0

    result = evaluate_ranking(
        np.zeros(100, dtype=np.int8),
        validation_scores,
        alert_rate=0.05,
        threshold=threshold,
    )
    assert result["alerts"] == 20
    assert result["alert_fraction"] == 0.20
    assert result["top_k"] == 5


def test_top_k_tie_breaking_is_exact_and_deterministic() -> None:
    scores = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 1.0])
    labels = np.array([1, 1, 1, 1, 1, 0], dtype=np.int8)

    first = evaluate_ranking(labels, scores, alert_rate=0.5)
    second = evaluate_ranking(labels, scores, alert_rate=0.5)

    assert first["top_k"] == 3
    assert first["top_k_precision"] == 1.0
    assert first["top_k_recall"] == 3 / 5
    assert first == second


def test_metrics_handle_no_positive_labels() -> None:
    result = evaluate_ranking(np.zeros(10, dtype=np.int8), np.arange(10, dtype=float))
    assert np.isnan(result["average_precision"])
    assert np.isnan(result["roc_auc"])
    assert result["top_k_recall"] == 0.0


def test_subsample_is_reproducible_and_bounded() -> None:
    X = np.arange(300, dtype=float).reshape(100, 3)
    first = deterministic_subsample(X, max_rows=12, random_state=7)
    second = deterministic_subsample(X, max_rows=12, random_state=7)
    assert first.shape == (12, 3)
    np.testing.assert_array_equal(first, second)


def test_classical_detectors_return_higher_anomaly_scores() -> None:
    rng = np.random.default_rng(12)
    X_train = rng.normal(size=(150, 4))
    X_eval = np.vstack([rng.normal(size=(10, 4)), np.full((2, 4), 8.0)])

    for name in ("isolation_forest", "lof", "one_class_svm", "elliptic_envelope"):
        spec = make_detector(
            name,
            random_state=12,
            lof_neighbors=10,
            lof_max_train_rows=100,
            svm_max_train_rows=100,
        )
        spec.estimator.fit(X_train[: spec.max_train_rows or len(X_train)])
        scores = anomaly_scores(spec.estimator, X_eval)
        assert scores.shape == (12,)
        assert scores[-2:].mean() > scores[:10].mean()
