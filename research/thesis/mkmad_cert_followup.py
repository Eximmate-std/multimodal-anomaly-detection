"""Matched chronological CERT controls for the dense MKMAD adaptation."""

import argparse
import hashlib
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from cert_mkmad_chronological import query_scores
from scipy.spatial.distance import cdist
from thesis_pilot import ranking

from mad.evaluation.classification import validation_threshold

SOURCES = ("http", "device", "file", "email", "logon")
SPLITS = ("train", "validation", "test")
GROUPS = {"five_counts": SOURCES, "http_device": ("http", "device")}


def load_data(root):
    """Use parquet order so seed-based reference rows match earlier MFIOD runs."""
    columns = [
        "window_id",
        "window_start",
        "user_id",
        *(f"{s}_events" for s in SOURCES),
    ]
    windows = {
        split: pd.read_parquet(root / f"splits/1d_{split}.parquet", columns=columns)
        for split in SPLITS
    }
    for left, right in pairwise(SPLITS):
        if windows[left].window_start.max() >= windows[right].window_start.min():
            raise ValueError(f"{left} and {right} are not separated chronologically")
    catalog = pd.read_parquet(
        root / "labels/window_labels_1d.parquet",
        columns=[
            "window_id",
            "window_start",
            "observable_label",
            "observable_incident_ids",
        ],
    )
    if catalog.window_id.duplicated().any():
        raise ValueError("Duplicate window IDs in CERT labels")
    positive = catalog.loc[catalog.observable_label.eq(1)].copy()
    positive["incident"] = positive.observable_incident_ids.fillna("").str.split(",")
    positive = positive.explode("incident")
    if positive.incident.eq("").any():
        raise ValueError("A positive window has no incident identifier")
    first = positive.groupby("incident").window_start.min()

    labels = {}
    for split in SPLITS[1:]:
        aligned = windows[split][["window_id"]].merge(
            catalog[["window_id", "observable_label"]],
            on="window_id",
            how="left",
            validate="one_to_one",
        )
        if not aligned.observable_label.isin((0, 1)).all():
            raise ValueError(f"{split} has missing or nonbinary observable labels")
        labels[split] = aligned.observable_label.to_numpy(dtype=np.int8)
    return windows, labels, positive, first


def fifth_neighbor(ref, queries):
    """Distance to the fifth reference neighbor, after train-only min–max scaling."""
    low = ref.min(axis=0)
    span = np.ptp(ref, axis=0)
    span[span == 0] = 1
    distances = cdist((queries - low) / span, (ref - low) / span)
    return np.partition(distances, 4, axis=1)[:, 4]


def unique_query_scores(ref, queries, scorer):
    """Cache identical queries within a split without altering their scores."""
    unique, inverse = np.unique(queries, axis=0, return_inverse=True)
    return scorer(ref, unique)[inverse]


def observable_incidents(frame, score, threshold, positive, first):
    alerts = frame[["window_id", "user_id"]].assign(alert=score >= threshold)
    windows = positive.merge(alerts, on="window_id", validate="many_to_one")
    detected = windows.loc[windows.alert]
    starts = detected.groupby("incident").window_start.min()
    delays = (starts - first.reindex(starts.index)).dt.total_seconds() / 3600 + 24
    return dict(
        observable_users=windows.user_id.nunique(),
        observable_users_detected=detected.user_id.nunique(),
        observable_incidents=windows.incident.nunique(),
        observable_incidents_detected=len(starts),
        median_delay_from_first_observable_window_start_hours=delays.median(),
    )


def run(root, reference_rows, seeds, sigma):
    windows, targets, positive, first = load_data(root)
    scorers = {
        "mkmad": lambda ref, x: query_scores(ref, x, sigma),
        "5nn": fifth_neighbor,
    }
    matrices = {
        group: {
            split: windows[split][[f"{s}_events" for s in sources]].to_numpy(
                dtype=float
            )
            for split in SPLITS
        }
        for group, sources in GROUPS.items()
    }
    if any(
        not np.isfinite(x).all() for parts in matrices.values() for x in parts.values()
    ):
        raise ValueError("CERT window counts must be finite")
    for seed in seeds:
        train = windows["train"]
        ids = np.sort(
            np.random.default_rng(seed).choice(
                len(train), reference_rows, replace=False
            )
        )
        fingerprint = hashlib.sha256(
            "\n".join(train.iloc[ids].window_id.astype(str)).encode()
        ).hexdigest()
        for group, values in matrices.items():
            ref = values["train"][ids]
            for name, scorer in scorers.items():
                start = time.perf_counter()
                scores = {
                    split: unique_query_scores(ref, values[split], scorer)
                    for split in SPLITS[1:]
                }
                elapsed = time.perf_counter() - start
                cutoff = validation_threshold(scores["validation"])
                print(f"{seed} {group} {name} {elapsed:.1f}s", flush=True)
                for split, score in scores.items():
                    yield dict(
                        model=name,
                        protocol="chronological_fixed_train_reference",
                        representation=group,
                        features=len(GROUPS[group]),
                        split=split,
                        reference_rows=reference_rows,
                        reference_seed=seed,
                        reference_window_ids_sha256=fingerprint,
                        sigma=sigma if name == "mkmad" else None,
                        val_and_test_score_seconds=elapsed,
                        **ranking(targets[split], score, cutoff),
                        **observable_incidents(
                            windows[split], score, cutoff, positive, first
                        ),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-rows", default=64, type=int)
    parser.add_argument("--seeds", default=(42, 17, 2025), nargs="+", type=int)
    parser.add_argument("--sigma", default=0.5, type=float)
    args = parser.parse_args()
    if args.reference_rows < 5 or not np.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("Choose at least five reference rows and a finite positive sigma")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    rows = list(run(args.cert, args.reference_rows, args.seeds, args.sigma))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
