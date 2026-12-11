"""Combine three anomaly scores on the six verified, unordered benchmarks."""

import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from mfiod import MFIOD
from mkmad_followup_benchmarks import (
    DATASETS,
    EXTRA_DATASETS,
    METRIC_FIELDS,
    distance_matrices,
    kernel_engine,
    mkmad_exact,
)
from thesis_pilot import ranking

from mad.models.mkmad import MKMADInspiredDetector

BONUS = 0.30
SIGMA = 0.30
DATASET_ORDER = (*EXTRA_DATASETS, *DATASETS)


def percentiles(scores):
    """Empirical mid-rank percentiles. Equal scores get equal percentiles."""
    ranked = np.sort(scores)
    left = np.searchsorted(ranked, scores, side="left")
    right = np.searchsorted(ranked, scores, side="right")
    return (left + right) / (2 * len(ranked))


def combine(primary, mfiod, mkmad):
    p, q, r = (percentiles(s) for s in (primary, mfiod, mkmad))
    supplement = (q + r) / 2
    return {
        "mkmad_inspired": primary,
        "mfiod_auto": mfiod,
        "mkmad_dense": mkmad,
        "rank_mean": (p + q + r) / 3,
        "peak_bonus": p + BONUS * (1 - p) * supplement,
    }


def score_benchmarks(data_dir, output, accumulate, threads, datasets):
    fields = [
        "dataset",
        "sha256",
        "protocol",
        "model",
        "layout",
        "sigma",
        "mfiod_scales",
        "bonus_weight",
        "dataset_seconds",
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
            start = perf_counter()
            mixed_types = nominal.any() and (~nominal).any()
            mask = nominal if mixed_types else np.arange(x.shape[1]) < x.shape[1] // 2

            span = np.ptp(x, axis=0)
            scaled = (x - x.min(axis=0)) / np.where(span, span, 1)
            scaled[:, nominal] = x[:, nominal]
            blocks = {"first": scaled[:, mask], "second": scaled[:, ~mask]}
            primary = (
                MKMADInspiredDetector(random_state=42).fit(blocks).score_samples(blocks)
            )

            groups = [np.flatnonzero(mask), np.flatnonzero(~mask)]
            kernels = [
                np.exp(-dist / SIGMA**2) if numeric else dist
                for numeric, dist in distance_matrices(x, nominal, groups)
            ]
            exact = mkmad_exact(kernels, accumulate, threads)
            mfiod_model = MFIOD(device="cpu", batch_size=256).fit(x, nominals=nominal)
            mfiod = mfiod_model.predict_score()
            elapsed = perf_counter() - start

            for model, score in combine(primary, mfiod, exact).items():
                row = ranking(y, score)
                writer.writerow(
                    {
                        "dataset": dataset,
                        "sha256": digest,
                        "protocol": "transductive_full_benchmark",
                        "model": model,
                        "layout": "by_type" if mixed_types else "positional_split",
                        "sigma": SIGMA,
                        "mfiod_scales": mfiod_model.lambdas_.tolist(),
                        "bonus_weight": BONUS,
                        "dataset_seconds": elapsed,
                        **{field: row[field] for field in METRIC_FIELDS},
                    }
                )
                print(
                    f"{dataset} {model} AP={row['average_precision']:.6f} "
                    f"AUC={row['roc_auc']:.6f} P(t)={row['pt']:.6f}",
                    flush=True,
                )
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASET_ORDER, default=list(DATASET_ORDER)
    )
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    score_benchmarks(
        args.data, args.output, kernel_engine(args.engine), args.threads, args.datasets
    )


if __name__ == "__main__":
    main()
