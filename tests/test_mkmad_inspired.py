from __future__ import annotations

import numpy as np
import pytest

from mad.models.mkmad import (
    MKMADInspiredDetector,
    _fuse_tnorm,
    _median_squared_distance,
)


def test_t_norm_fusion_operators() -> None:
    first = np.array([[0.2, 0.8]], dtype=np.float32)
    second = np.array([[0.5, 0.6]], dtype=np.float32)
    np.testing.assert_allclose(_fuse_tnorm([first, second], "minimum"), [[0.2, 0.6]])
    np.testing.assert_allclose(_fuse_tnorm([first, second], "product"), [[0.1, 0.48]])
    np.testing.assert_allclose(
        _fuse_tnorm([first, second], "lukasiewicz"), [[0.0, 0.4]], atol=1e-7
    )


def test_median_squared_distance_handles_constant_blocks() -> None:
    values = np.ones((8, 3), dtype=float)
    assert _median_squared_distance(values, random_state=7) == 1.0


@pytest.mark.parametrize("t_norm", ["minimum", "product", "lukasiewicz"])
def test_mkmad_inspired_detector_returns_finite_scores(t_norm: str) -> None:
    rng = np.random.default_rng(19)
    train = {
        "logon": rng.normal(size=(48, 3)),
        "device": rng.normal(size=(48, 2)),
        "http": rng.normal(size=(48, 4)),
    }
    query = {}
    for name, values in train.items():
        query[name] = rng.normal(size=(11, values.shape[1]))
    detector = MKMADInspiredDetector(
        t_norm=t_norm,  # type: ignore[arg-type]
        max_reference_rows=32,
        n_anchors=9,
        n_neighbors=5,
        batch_size=4,
        random_state=23,
    )
    fitted = detector.fit(train)
    scores, components = fitted.score_samples(query, return_components=True)

    assert scores.shape == (11,)
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert set(components) == set(train)
    assert all(np.isfinite(values).all() for values in components.values())
    assert detector.n_reference_ == 32


def test_detector_is_deterministic_for_fixed_seed() -> None:
    rng = np.random.default_rng(31)
    train = {
        "a": rng.normal(size=(30, 2)),
        "b": rng.normal(size=(30, 3)),
    }
    query = {
        "a": rng.normal(size=(6, 2)),
        "b": rng.normal(size=(6, 3)),
    }
    params = {
        "max_reference_rows": 20,
        "n_anchors": 7,
        "n_neighbors": 4,
        "random_state": 11,
    }
    first = MKMADInspiredDetector(**params).fit(train).score_samples(query)
    second = MKMADInspiredDetector(**params).fit(train).score_samples(query)
    np.testing.assert_allclose(first, second)


def test_detector_rejects_misaligned_modalities() -> None:
    detector = MKMADInspiredDetector(max_reference_rows=10, n_anchors=4, n_neighbors=3)
    with pytest.raises(ValueError, match="same row count"):
        detector.fit({"a": np.ones((8, 2)), "b": np.ones((7, 2))})
