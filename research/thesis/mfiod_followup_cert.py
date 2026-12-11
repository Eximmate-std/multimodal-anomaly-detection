"""Evaluate the unchanged author MFIOD on CERT with matched reference designs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from mfiod import MFIOD
from thesis_pilot import ranking

from mad.evaluation.classification import validation_threshold

SOURCES = ("http", "device", "file", "email", "logon")
COUNTS = tuple(f"{source}_events" for source in SOURCES)
HISTORY = tuple(f"history_{source}_events_zscore" for source in SOURCES)
SPLITS = ("train", "validation", "test")


def subset(size, count, seed):
    if not 2 <= count <= size:
        raise ValueError(f"Expected a sample size between 2 and {size}")
    return np.sort(np.random.default_rng(seed).choice(size, count, replace=False))


def prepare(root, profile):
    features = COUNTS if profile == "counts" else COUNTS + HISTORY
    windows = {
        split: pd.read_parquet(
            root / f"splits/1d_{split}.parquet",
            columns=["window_id", "window_start", *features],
        )
        for split in SPLITS
    }
    if any(w.window_id.duplicated().any() for w in windows.values()):
        raise ValueError("Duplicate window ID within a split")
    if any(
        windows[left].window_start.max() >= windows[right].window_start.min()
        for left, right in zip(SPLITS[:-1], SPLITS[1:], strict=True)
    ):
        raise ValueError("Partitions must be chronological and disjoint")
    # Preserve the event counts. In the personal ablation add only past-window
    # deviations as magnitudes. Zero is neutral when no deviation is available.
    matrices = {}
    for split, w in windows.items():
        counts = w[list(COUNTS)].to_numpy(float)
        if profile == "personal":
            hist = w[list(HISTORY)].abs().fillna(0).to_numpy(float)
            counts = np.column_stack((counts, hist))
        if not np.isfinite(counts).all():
            raise ValueError(f"Nonfinite model input in {split}")
        matrices[split] = counts
    return windows, matrices, features


def chronological_scores(model, matrix):
    """Deduplicate identical numeric vectors before the unchanged author call.

    The author API scores queries against a frozen reference, independently of
    other query rows. Scoring one representative per vector is exact.
    """
    distinct, inverse = np.unique(matrix, axis=0, return_inverse=True)
    return model.predict_score(distinct)[inverse]


def fit_model(matrix):
    model = MFIOD(device="cpu", batch_size=128)
    return model.fit(matrix, nominals=np.zeros(matrix.shape[1], dtype=bool))


def reference_hash(windows, selected):
    ordered_ids = windows.window_id.iloc[selected].astype(str)
    return hashlib.sha256("\n".join(ordered_ids).encode("utf-8")).hexdigest()


def evaluate(windows, scores, catalog, threshold=None):
    labels = catalog.loc[windows.window_id]
    y = labels.observable_label.to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected complete binary observable labels")
    row = ranking(y, scores, threshold)
    if threshold is not None:
        membership = labels.loc[labels.observable_label.eq(1)]
        incident = membership.observable_incident_ids.str.split(",")
        if incident.isna().any() or incident.map(lambda ids: "" in ids).any():
            raise ValueError("Positive window with missing incident ID")
        alert_membership = labels.loc[
            labels.observable_label.eq(1) & (scores >= threshold)
        ]
        hit_incidents = alert_membership.observable_incident_ids.str.split(
            ","
        ).explode()
        row.update(
            observable_incidents=incident.explode().nunique(),
            observable_incidents_detected=hit_incidents.nunique(),
        )
    return row


def run(root, protocol, profile, seeds, sample_count):
    windows, matrix, features = prepare(root, profile)
    catalog = pd.read_parquet(
        root / "labels/window_labels_1d.parquet",
        columns=["window_id", "observable_label", "observable_incident_ids"],
    ).set_index("window_id")
    if not catalog.index.is_unique:
        raise ValueError("Duplicate window ID in label catalog")
    for seed in seeds:
        started = perf_counter()
        if protocol == "chronological":
            selected = subset(len(windows["train"]), sample_count, seed)
            fit_split = "train"
            model = fit_model(matrix[fit_split][selected])
            scores = {s: chronological_scores(model, matrix[s]) for s in SPLITS[1:]}
            threshold = validation_threshold(scores["validation"])
            parts = [(s, windows[s], scores[s]) for s in SPLITS[1:]]
        else:
            fit_split = "test"
            selected = subset(len(windows[fit_split]), sample_count, seed)
            model = fit_model(matrix[fit_split][selected])
            threshold = None
            parts = [
                (
                    "test_subset",
                    windows[fit_split].iloc[selected],
                    model.predict_score(),
                )
            ]
        elapsed = perf_counter() - started
        config = dict(
            model="mfiod_author_v1.1",
            protocol=protocol,
            features=",".join(features),
            profile=profile,
            seed=seed,
            reference_rows=sample_count,
            reference_hash=reference_hash(windows[fit_split], selected),
            auto_radii=json.dumps(model.lambdas_.tolist()),
            attribute_bins=json.dumps(model.bins_),
            seconds=round(elapsed, 3),
        )
        for split, records, score in parts:
            row = evaluate(records, score, catalog, threshold)
            print(
                f"{protocol=} {profile=} {seed=} {split=} "
                f"positives={row['n_positive']} AP={row['average_precision']:.6g}",
                flush=True,
            )
            yield dict(split=split, **config, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument(
        "--protocol", choices=("chronological", "retrospective"), required=True
    )
    parser.add_argument("--profile", choices=("counts", "personal"), default="counts")
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument("--sample-count", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = run(args.cert, args.protocol, args.profile, args.seeds, args.sample_count)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
