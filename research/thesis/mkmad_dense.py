"""Dense minimum-fusion MKMAD, equations 8–9, 16, 33–37."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from thesis_pilot import ranking


def mkmad(kernels):
    n = len(kernels[0])
    score = np.zeros(n)
    for i, own in enumerate(kernels):
        other = np.minimum.reduce([k for j, k in enumerate(kernels) if i != j])
        mass = own.mean(axis=1)
        complement = 1 - other
        for start in range(0, n, 4):
            rows = slice(start, start + 4)
            membership = own[rows, None, :]
            lower = np.maximum(complement, membership).min(axis=2)
            upper = np.minimum(other, membership).max(axis=2)
            if np.any(lower > own[rows]) or np.any(upper < own[rows]):
                raise ValueError("Sandwich inclusion violated")
            accuracy = lower.sum(axis=1) / upper.sum(axis=1)
            score[rows] += (1 - accuracy * mass[rows]) * (1 - np.cbrt(mass[rows]))
    return score / n


def scaled(x):
    span = np.ptp(x, axis=0)
    return (x - x.min(axis=0)) / np.where(span, span, 1)


def rbf(x, sigma):
    return np.exp(-cdist(scaled(x), scaled(x), "sqeuclidean") / sigma**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.benchmarks.glob("*.npz")):
        if not path.stem.startswith(
            ("hepatitis_2_9", "german_1_14", "cardiotocography_2and3_33")
        ):
            continue
        with np.load(path, allow_pickle=False) as data:
            x, y = data["X"], data["y"]
            nominal = data["nominals"].astype(bool) if "nominals" in data else None
        if (
            not path.stem.startswith("cardiotocography")
            and nominal is not None
            and nominal.any()
        ):
            cat = 1 - cdist(x[:, nominal], x[:, nominal], "hamming")
            kernels = [cat, rbf(x[:, ~nominal], args.sigma)]
            grouping = "nominal_numeric"
        else:
            left, right = np.array_split(x, 2, axis=1)
            kernels = [rbf(left, args.sigma), rbf(right, args.sigma)]
            grouping = "positional_split"
        score = mkmad(kernels)
        rows.append(
            dict(
                dataset=path.stem,
                sigma=args.sigma,
                grouping=grouping,
                **ranking(y, score),
            )
        )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
