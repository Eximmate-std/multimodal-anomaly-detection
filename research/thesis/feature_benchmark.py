"""Static benchmark feature and split comparison using fixed training references."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from fusion_benchmark import DATASET_ORDER
from mfiod_followup_cert import chronological_scores
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from thesis_pilot import ranking

from mad.evaluation.classification import validation_threshold
from mad.models.mkmad import MKMADInspiredDetector

SPACES = ("raw", "rank", "rank_local")
FUSION_WEIGHT = 0.30
SIGMA = 0.30


def percentile(reference, values):
    ordered = np.sort(reference)
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    return (left + right) / (2 * len(ordered))


def rank_columns(x, train, nominal):
    transformed = x.copy()
    for col in np.flatnonzero(~nominal):
        transformed[:, col] = percentile(x[train, col], x[:, col])
    return transformed


def local_descriptors(x, train, nominal):
    """Mixed distances to past reference, omitting each training row itself."""
    n_rows, n_features = x.shape
    distances = np.zeros((n_rows, len(train)), dtype=np.float64)
    if nominal.any():
        distances += nominal.sum() * cdist(
            x[:, nominal], x[train][:, nominal], "hamming"
        )
    if (~nominal).any():
        distances += cdist(x[:, ~nominal], x[train][:, ~nominal], "cityblock")
    distances /= n_features
    distances[train, np.arange(len(train))] = np.inf
    neighbors = np.partition(distances, (0, 4, 14), axis=1)[:, [0, 4, 14]]
    marginal = np.empty_like(x)
    for col in range(x.shape[1]):
        values = x[:, col]
        if nominal[col]:
            categories, total = np.unique(values[train], return_counts=True)
            indices = np.searchsorted(categories, values)
            valid = np.minimum(indices, len(categories) - 1)
            count = np.where(categories[valid] == values, total[valid], 0)
            probability = (count + 1) / (len(train) + 1)
        else:
            probability = np.maximum(
                2 * np.minimum(values, 1 - values), 1 / (len(train) + 1)
            )
        marginal[:, col] = -np.log(probability)
    return np.column_stack((neighbors, marginal.mean(axis=1)))


def preprocessing(x, train, nominal, space):
    cols = np.arange(x.shape[1])
    if nominal.any() and (~nominal).any():
        groups = [cols[nominal], cols[~nominal]]
    else:
        groups = list(np.array_split(cols, 2))
    use_ranks = space.startswith("rank")
    transformed = rank_columns(x, train, nominal) if use_ranks else x.copy()
    if space.endswith("_local"):
        local_base = transformed if use_ranks else rank_columns(x, train, nominal)
        neighbors = local_descriptors(local_base, train, nominal)
        groups.append(np.arange(x.shape[1], x.shape[1] + neighbors.shape[1]))
        transformed = np.column_stack((transformed, neighbors))
        nominal = np.r_[nominal, np.zeros(neighbors.shape[1], dtype=bool)]
    return transformed, nominal, groups


def blocks_and_kernels(x, train, nominal, groups, categorical_encoding):
    """Produce train-scaled blocks, each marked as categorical or numerical."""
    lo = x[train].min(axis=0)
    span = np.ptp(x[train], axis=0)
    scaled = (x - lo) / np.where(span, span, 1)
    blocks = {}
    kernel_inputs = []
    for i, group in enumerate(groups):
        is_nominal = bool(nominal[group].all())
        if is_nominal:
            kernel = x[:, group]
            values = kernel
            if categorical_encoding:
                indicators = []
                for col in group:
                    category = np.unique(x[train, col])
                    known = x[:, col, None] == category
                    indicators.extend((known, ~known.any(axis=1, keepdims=True)))
                values = np.column_stack(indicators).astype(float)
        else:
            kernel = values = scaled[:, group]
        blocks[str(i)] = values
        kernel_inputs.append((is_nominal, kernel))
    return blocks, kernel_inputs


def kernel(values, nominal, left, right, sigma):
    if nominal:
        return 1 - cdist(values[left], values[right], "hamming")
    return np.exp(-cdist(values[left], values[right], "sqeuclidean") / sigma**2)


def heldout_mkmad(kernel_inputs, ref, query, sigma=SIGMA):
    """Apply the published fuzzy operators on reference plus one query at a time."""
    edges = [kernel(x, nominal, ref, ref, sigma) for nominal, x in kernel_inputs]
    links = [kernel(x, nominal, query, ref, sigma) for nominal, x in kernel_inputs]
    n = len(ref) + 1
    score = np.zeros(len(query))
    for pos, own in enumerate(links):
        relation = np.minimum.reduce(
            [value for j, value in enumerate(edges) if j != pos]
        )
        bridge = np.minimum.reduce([value for j, value in enumerate(links) if j != pos])
        for start in range(0, len(query), 128):
            rows = slice(start, start + 128)
            own_rows = own[rows]
            bridge_rows = bridge[rows]
            lower = np.maximum(1 - relation, own_rows[:, None, :]).min(axis=2)
            upper = np.minimum(relation, own_rows[:, None, :]).max(axis=2)
            upper = np.maximum(upper, bridge_rows)
            lower_self = np.maximum(1 - bridge_rows, own_rows).min(axis=1)
            accuracy = (lower.sum(axis=1) + lower_self) / (upper.sum(axis=1) + 1)
            mass = (own_rows.sum(axis=1) + 1) / n
            score[rows] += (1 - accuracy * mass) * (1 - np.cbrt(mass))
    return score / n


def detectors(x, nominal, train, reference, queries, space):
    transformed, nominal, groups = preprocessing(x, train, nominal, space)
    blocks, kernels = blocks_and_kernels(
        transformed, train, nominal, groups, space.startswith("rank")
    )
    inspired = MKMADInspiredDetector(random_state=42).fit(
        {name: values[reference] for name, values in blocks.items()}
    )
    mfiod = fit_model_with_mask(transformed[reference], nominal)
    score = {
        "mkmad_inspired": inspired.score_samples(
            {name: values[queries] for name, values in blocks.items()}
        ),
        "mfiod": chronological_scores(mfiod, transformed[queries]),
        "mkmad": heldout_mkmad(kernels, reference, queries),
    }
    if space == "rank_local":
        score["gower_knn_control"] = transformed[queries, -3]
    return score


def fit_model_with_mask(reference, nominal):
    from mfiod import MFIOD

    return MFIOD(device="cpu", batch_size=128).fit(reference, nominals=nominal)


def fusions(score, n_cal):
    ranks = {
        name: percentile(values[:n_cal], values)
        for name, values in score.items()
        if name != "gower_knn_control"
    }
    primary = ranks["mkmad_inspired"]
    papers = (ranks["mfiod"] + ranks["mkmad"]) / 2
    return score | {
        "rank_mean": (primary + 2 * papers) / 3,
        "peak_bonus": primary + FUSION_WEIGHT * (1 - primary) * papers,
    }


def split_indices(y, seed):
    outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for fold, (valid, test) in enumerate(outer.split(np.zeros(len(y)), y), 1):
        train, calibration = train_test_split(
            valid, test_size=0.25, stratify=y[valid], random_state=seed + fold
        )
        yield fold, np.sort(train), np.sort(calibration), np.sort(test)


def metric_row(y, values, count, budget):
    threshold = validation_threshold(values[:count], alert_rate=budget)
    test = values[count:]
    metrics = ranking(y, test, threshold)
    positively_ranked = np.argsort(-test, kind="stable")[: y.sum()]
    metrics["pt_hits"] = int(y[positively_ranked].sum())
    k = metrics["top_k"]
    metrics["top_k_hits"] = (
        int(y[positively_ranked].sum())
        if k == y.sum()
        else int(y[np.argsort(-test, kind="stable")[:k]].sum())
    )
    return metrics


def run(x, nominal, y, seed, max_refs, spaces):
    for fold, train, calibration, test in split_indices(y, seed):
        start = perf_counter()
        rng = np.random.default_rng(seed + fold)
        ref = np.sort(rng.choice(train, min(len(train), max_refs), replace=False))
        queries = np.r_[calibration, test]
        experimental = {}
        for space in spaces:
            scores = fusions(
                detectors(x, nominal, train, ref, queries, space), len(calibration)
            )
            for model, values in scores.items():
                experimental.setdefault(model, {})[space] = (
                    float(
                        average_precision_score(
                            y[calibration], values[: len(calibration)]
                        )
                    ),
                    values,
                )
        for model, candidates in experimental.items():
            selected = max(candidates, key=lambda space: candidates[space][0])
            for space, (calibration_ap, values) in candidates.items():
                yield dict(
                    fold=fold,
                    split_seed=seed,
                    train_rows=len(train),
                    reference_rows=len(ref),
                    calibration_rows=len(calibration),
                    calibration_positives=int(y[calibration].sum()),
                    ref_sha256=hashlib.sha256(ref.astype("<i8").tobytes()).hexdigest(),
                    model=model,
                    space=space,
                    selected_by_calibration=selected == space,
                    calibration_ap=calibration_ap,
                    **metric_row(y[test], values, len(calibration), 0.005),
                )
        print(f"fold {fold} finished in {perf_counter() - start:.1f} s", flush=True)


def summarise(results):
    selected = results.loc[results.selected_by_calibration].assign(
        space="select_by_calibration_ap"
    )
    frame = pd.concat((results, selected), ignore_index=True)
    table = (
        frame.groupby(["dataset", "model", "space"], sort=False)
        .agg(
            n_rows=("n_rows", "sum"),
            n_positive=("n_positive", "sum"),
            n_folds=("fold", "count"),
            ap_mean=("average_precision", "mean"),
            auc_mean=("roc_auc", "mean"),
            pt_hits=("pt_hits", "sum"),
            total_top_k=("top_k", "sum"),
            hits_top_k=("top_k_hits", "sum"),
            alerts=("alerts", "sum"),
            alerts_without_label=("alerts_on_unlabeled", "sum"),
        )
        .reset_index()
    )
    return table.assign(
        pt=table.pt_hits / table.n_positive,
        precision_at_0_5_percent=table.hits_top_k / table.total_top_k,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--reference-rows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASET_ORDER, default=DATASET_ORDER
    )
    parser.add_argument(
        "--spaces", nargs="+", choices=(*SPACES, "raw_local"), default=SPACES
    )
    args = parser.parse_args()
    if args.reference_rows < 5 or any(
        path.exists() for path in (args.output, args.summary)
    ):
        parser.error("Choose at least five reference rows and fresh output paths")
    frames = []
    for name in args.datasets:
        path = args.data / f"{name}.npz"
        print(f"Starting {name}", flush=True)
        with np.load(path, allow_pickle=False) as data:
            x, y = data["X"].astype(float), data["y"].astype(np.int8)
            nominal = data["nominals"].astype(bool)
        frames.append(
            pd.DataFrame(
                run(x, nominal, y, args.seed, args.reference_rows, args.spaces)
            ).assign(
                dataset=name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                protocol="new_rows_fixed_reference_3_fold",
                mkmad_sigma=SIGMA,
            )
        )
        pd.concat(frames, ignore_index=True).to_csv(args.output, index=False)
    result = pd.concat(frames, ignore_index=True)
    summarise(result).to_csv(args.summary, index=False)


if __name__ == "__main__":
    main()
