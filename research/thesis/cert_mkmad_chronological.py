"""MKMAD on reference plus one query at a time (chronological adaptation)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from thesis_pilot import ranking

from mad.data import load_experiment_splits
from mad.evaluation.classification import validation_threshold


def query_scores(ref, queries, sigma=0.5):
    lo = ref.min(axis=0)
    span = np.ptp(ref, axis=0)
    span[span == 0] = 1
    ref = (ref - lo) / span
    queries = (queries - lo) / span
    edges = [
        np.exp(-cdist(a[:, None], a[:, None], "sqeuclidean") / sigma**2) for a in ref.T
    ]
    n = len(ref) + 1
    result = np.zeros(len(queries))
    for start in range(0, len(queries), 256):
        block = queries[start : start + 256]
        similarities = [
            np.exp(-((b[:, None] - a) ** 2) / sigma**2)
            for a, b in zip(ref.T, block.T, strict=True)
        ]
        for col, own in enumerate(similarities):
            relation = np.minimum.reduce([v for j, v in enumerate(edges) if j != col])
            bridge = np.minimum.reduce(
                [v for j, v in enumerate(similarities) if j != col]
            )
            lower = np.maximum(1 - relation, own[:, None, :]).min(axis=2)
            upper = np.minimum(relation, own[:, None, :]).max(axis=2)
            # Add the query to the universe. Its own membership is one.
            upper = np.maximum(upper, bridge)
            lower_self = np.maximum(1 - bridge, own).min(axis=1)
            accuracy = (lower.sum(axis=1) + lower_self) / (upper.sum(axis=1) + 1)
            mass = (own.sum(axis=1) + 1) / n
            result[start : start + len(block)] += (1 - accuracy * mass) * (
                1 - np.cbrt(mass)
            )
    return result / n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = "http", "device", "file", "email", "logon"
    data = [
        load_experiment_splits(args.cert, feature_set=s, window="1d") for s in sources
    ]
    splits = ("train", "validation", "test")
    values = {
        split: np.column_stack(
            [d.X[split][f"{s}_events"] for d, s in zip(data, sources, strict=True)]
        ).astype(float)
        for split in splits
    }
    ids = np.sort(
        np.random.default_rng(42).choice(len(values["train"]), 48, replace=False)
    )
    scores = {
        split: query_scores(values["train"][ids], values[split]) for split in splits[1:]
    }
    threshold = validation_threshold(scores["validation"])
    rows = [
        dict(
            split=s,
            reference=48,
            seed=42,
            sigma=0.5,
            **ranking(data[0].y[s].to_numpy(), scores[s], threshold),
        )
        for s in splits[1:]
    ]
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
