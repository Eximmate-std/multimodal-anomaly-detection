import numpy as np
from feature_lanl_fast import BatchedMFIOD
from mfiod import MFIOD


def test_batched_mfiod_matches_author_with_duplicates_and_empty_support():
    rng = np.random.default_rng(42)
    reference = rng.random((32, 7))
    queries = np.concatenate(
        (rng.random((245, 7)), reference, reference, np.ones((8, 7)) * 20)
    )
    nominal = np.zeros(7, dtype=bool)
    original, batched = [
        kind(device="cpu", batch_size=128).fit(reference, nominals=nominal)
        for kind in (MFIOD, BatchedMFIOD)
    ]
    np.testing.assert_allclose(batched.lambdas_, original.lambdas_)
    np.testing.assert_allclose(
        batched.predict_score(), original.predict_score(), rtol=2e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        batched.predict_score(queries),
        original.predict_score(queries),
        rtol=2e-6,
        atol=1e-8,
    )
