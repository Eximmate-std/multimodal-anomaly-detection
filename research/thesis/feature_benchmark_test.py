import numpy as np
from feature_benchmark import heldout_mkmad, kernel, preprocessing, split_indices
from mkmad_dense import mkmad


def test_new_query_does_not_change_train_features_or_other_query():
    random = np.random.default_rng(42)
    values = np.column_stack((random.random(22), random.integers(0, 3, 22)))
    train = np.arange(20)
    nominal = np.array([False, True])
    original, _, _ = preprocessing(values, train, nominal, "rank_local")
    changed = values.copy()
    changed[-1] = [400, 6]
    actual, _, _ = preprocessing(changed, train, nominal, "rank_local")
    np.testing.assert_array_equal(actual[:-1], original[:-1])


def test_mixed_fixed_reference_matches_exact_dense_scoring_of_query_union():
    values = np.column_stack((np.linspace(0, 1, 9), np.arange(9) % 3))
    kernel_inputs = [(False, values[:, :1]), (True, values[:, 1:])]
    reference = np.arange(7)
    queries = np.array([7, 8])
    actual = heldout_mkmad(kernel_inputs, reference, queries)
    expected = []
    for query in queries:
        selected = np.r_[reference, query]
        relations = [
            kernel(x, nominal, selected, selected, 0.30) for nominal, x in kernel_inputs
        ]
        expected.append(mkmad(relations)[-1])
    np.testing.assert_allclose(actual, expected)


def test_outer_folds_hold_out_every_row_once_and_never_overlap():
    y = np.r_[np.zeros(45, dtype=int), np.ones(9, dtype=int)]
    all_tests = []
    for _, train, calibration, test in split_indices(y, 42):
        assert len(np.unique(np.r_[train, calibration, test])) == len(y)
        assert y[calibration].sum() > 0
        all_tests.extend(test.tolist())
    np.testing.assert_array_equal(np.sort(all_tests), np.arange(len(y)))
