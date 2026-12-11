"""Exact dense MKMAD implementation checks."""

import os

import numpy as np
import pytest
from mkmad_dense import mkmad
from mkmad_followup_benchmarks import kernel_engine, mkmad_exact
from scipy.spatial.distance import cdist


def test_sorted_bounds_match_full_dense_composition():
    path = os.environ.get("MKMAD_TEST_ENGINE")
    if path is None:
        pytest.skip("Set MKMAD_TEST_ENGINE to the compiled DLL path")
    engine = kernel_engine(path)
    rng = np.random.default_rng(42)
    x = rng.random((29, 3))
    duplicate = x[[0, 0, 12, 12]]
    x = np.concatenate([x, duplicate])
    categorical = (x > 0.5).astype(int)
    kernels = [
        np.exp(-cdist(x, x, "sqeuclidean") / 0.3**2),
        1 - cdist(categorical, categorical, "hamming"),
        np.exp(-cdist(x[:, :1], x[:, :1], "sqeuclidean") / 0.7**2),
    ]
    for selected in (kernels[:2], kernels):
        expected = mkmad(selected)
        actual = mkmad_exact(selected, engine, threads=1)
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-16)
        np.testing.assert_array_equal(mkmad_exact(selected, engine, threads=3), actual)


def test_one_modality_equals_pair_with_uninformative_modality():
    kernel = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.6], [0.2, 0.6, 1.0]])
    expected = mkmad([kernel, np.ones_like(kernel)])
    np.testing.assert_allclose(mkmad_exact([kernel], None), expected)
