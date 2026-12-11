import numpy as np
import pandas as pd
from mkmad_dense import mkmad
from thesis_pilot import ema_evidence


def test_uniform_granules_have_zero_score():
    score = mkmad([np.ones((4, 4)), np.ones((4, 4))])
    np.testing.assert_array_equal(score, np.zeros(4))


def test_dense_equations_on_identity():
    score = mkmad([np.eye(3), np.eye(3)])
    np.testing.assert_allclose(score, (2 / 3) ** 2 * (1 - np.cbrt(1 / 3)))


def test_ema_is_user_specific_and_causal():
    frame = pd.DataFrame(
        {"user_id": ["a", "b", "a", "a"], "window_start": [1, 1, 2, 3]}
    )
    prefix = ema_evidence(frame.iloc[:3], np.array([0.0, 1.0, 1.0]))
    extended = ema_evidence(frame, np.array([0.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(prefix, [0.0, 1.0, 0.25])
    np.testing.assert_array_equal(prefix, extended[:3])


def test_query_adaptation_matches_dense_universe():
    from cert_mkmad_chronological import query_scores
    from scipy.spatial.distance import cdist

    ref = np.array([[0.0, 0.0], [1.0, 1.0], [0.2, 0.5]])
    query = np.array([[1.5, 0.7]])
    universe = np.concatenate((ref, query))
    kernels = [
        np.exp(-cdist(col[:, None], col[:, None], "sqeuclidean") / 0.5**2)
        for col in universe.T
    ]
    np.testing.assert_allclose(query_scores(ref, query), mkmad(kernels)[-1:])
