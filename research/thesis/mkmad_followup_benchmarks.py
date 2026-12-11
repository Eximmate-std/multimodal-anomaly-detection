"""Compare exact dense MKMAD configurations on the verified author benchmarks."""

import argparse
import csv
import ctypes
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from thesis_pilot import ranking

DATASETS = {
    "hepatitis_2_9_variant1": 0.999,
    "german_1_14_variant1": 0.985,
    "cardiotocography_2and3_33_variant1": 0.889,
}
EXTRA_DATASETS = {
    "diabetes_tested_positive_26_variant1": 0.989,
    "heart270_2_16_variant1": 0.996,
    "lymphography": 0.996,
}
PUBLISHED_AUC = DATASETS | EXTRA_DATASETS
PAPER_SIGMAS = tuple(round(index * 0.05, 2) for index in range(2, 19))
METRIC_FIELDS = [
    "n_rows",
    "n_positive",
    "prevalence",
    "roc_auc",
    "average_precision",
    "top_k",
    "top_k_precision",
    "top_k_recall",
    "pt",
]


def kernel_engine(library):
    matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    accumulate = ctypes.CDLL(str(Path(library).resolve())).mkmad_accumulate
    accumulate.argtypes = [matrix, matrix, ctypes.c_int, ctypes.c_int, vector]
    accumulate.restype = None
    return accumulate


def mkmad_exact(kernels, accumulate, threads=1):
    """Minimum fusion with one contribution per modality."""
    n = len(kernels[0])
    score = np.zeros(n)
    if len(kernels) == 1:
        # Empty minimum fusion has identity one. All upper memberships are one,
        # all lower memberships are the minimum of the input granule.
        own = kernels[0]
        mass = own.mean(axis=1)
        return (1 - own.min(axis=1) * mass) * (1 - np.cbrt(mass)) / n
    for i, own in enumerate(kernels):
        other = np.ones_like(own)
        for j, member in enumerate(kernels):
            if j != i:
                np.minimum(other, member, out=other)
        accumulate(own, other, n, threads, score)
    return score


def layouts(x, nominal, include_columns):
    cols = np.arange(x.shape[1])
    if nominal.any() and (~nominal).any():
        yield "by_type", [cols[nominal], cols[~nominal]]
    elif nominal.all():
        yield "single_categorical_neutral_empty_fusion", [cols]
    else:
        yield "single_numeric_neutral_empty_fusion", [cols]
        yield "positional_split", np.array_split(cols, 2)
    if include_columns:
        yield "columnwise", [np.array([j]) for j in cols]


def distance_matrices(x, nominal, groups):
    for cols in groups:
        if nominal[cols].all():
            yield False, 1 - cdist(x[:, cols], x[:, cols], "hamming")
        elif not nominal[cols].any():
            values = x[:, cols].astype(np.float64)
            span = np.ptp(values, axis=0)
            values = (values - values.min(axis=0)) / np.where(span, span, 1)
            yield True, cdist(values, values, "sqeuclidean")
        else:
            raise ValueError("A group must be homogeneous")


def benchmark(data_dir, output, accumulate, threads, datasets, include_columns):
    fields = [
        "dataset",
        "sha256",
        "protocol",
        "layout",
        "n_modalities",
        "sigma",
        "sigma_policy",
        "published_auc",
        "seconds",
        *METRIC_FIELDS,
    ]
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for dataset in datasets:
            path = data_dir / f"{dataset}.npz"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                x, y = data["X"], data["y"]
                nominal = data["nominals"].astype(bool)
            for layout, groups in layouts(x, nominal, include_columns):
                distances = list(distance_matrices(x, nominal, groups))
                # Try the article's fixed default first. The whole benchmark is
                # used to describe sensitivity, including the selected maximum.
                sigmas = (
                    [0.3]
                    if layout == "columnwise" or nominal.all()
                    else [0.3, *(s for s in PAPER_SIGMAS if s != 0.3), 0.95]
                )
                for sigma in sigmas:
                    start = perf_counter()
                    kernels = [
                        np.exp(-dist / sigma**2) if numeric else dist
                        for numeric, dist in distances
                    ]
                    scores = mkmad_exact(kernels, accumulate, threads)
                    row = ranking(y, scores)
                    writer.writerow(
                        {
                            "dataset": dataset,
                            "sha256": digest,
                            "protocol": "transductive_full_benchmark",
                            "layout": layout,
                            "n_modalities": len(groups),
                            "sigma": sigma,
                            "sigma_policy": (
                                "paper_default"
                                if sigma == 0.3
                                else "table_endpoint"
                                if sigma == 0.95
                                else "paper_grid"
                            ),
                            "published_auc": PUBLISHED_AUC[dataset],
                            "seconds": perf_counter() - start,
                            **{key: row[key] for key in METRIC_FIELDS},
                        }
                    )
                    stream.flush()
                    print(
                        f"{dataset} {layout} {sigma:.2f} {row['roc_auc']:.6f}",
                        flush=True,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--datasets", nargs="+", choices=list(PUBLISHED_AUC), default=list(DATASETS)
    )
    parser.add_argument("--include-columns", action="store_true")
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    benchmark(
        args.data,
        args.output,
        kernel_engine(args.engine),
        args.threads,
        args.datasets,
        args.include_columns,
    )


if __name__ == "__main__":
    main()
