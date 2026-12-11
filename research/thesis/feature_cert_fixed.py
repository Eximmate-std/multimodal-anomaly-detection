"""Validation-selected feature spaces for the existing CERT 1d chronology."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from cert_mkmad_chronological import query_scores
from mfiod_followup_cert import (
    chronological_scores,
    evaluate,
    fit_model,
    reference_hash,
    subset,
)

from mad.evaluation.classification import validation_threshold
from mad.models.mkmad import MKMADInspiredDetector

SOURCES = ("http", "device", "file", "email", "logon")
COUNTS = tuple(f"{source}_events" for source in SOURCES)
ZS = tuple(f"history_{source}_events_zscore" for source in SOURCES)
NOVELTY = (
    "http_new_host_events",
    "file_new_extension_events",
    "email_new_recipient_events",
    "device_new_pc_events",
    "logon_new_pc_events",
)
SEQUENCE = (
    "device_to_file_transitions",
    "file_to_http_transitions",
    "device_to_http_transitions",
)
COLUMNS = (
    *COUNTS,
    *ZS,
    *NOVELTY,
    *SEQUENCE,
    "history_http_events_mean_30",
    "http_unique_hosts",
    "http_unique_urls",
)
SPLITS = ("train", "validation", "test")
SPACES = (
    "raw_counts",
    "log_counts",
    "personal_deviations",
    "personal_ranks",
    "counts_and_personal",
    "http_profile",
    "http_profile_rank",
    "behavior_events",
    "behavior_personal",
)
SIGMA = 0.30
ALERT_RATE = 0.005


def matrix(frame, space):
    """Use a fixed whitelist of information available at the window close."""
    counts = frame.loc[:, COUNTS].fillna(0).to_numpy(dtype=float)
    residuals = frame.loc[:, ZS].fillna(0).abs().to_numpy(dtype=float)
    if space == "raw_counts":
        return counts
    if space == "log_counts":
        return np.log1p(counts)
    if space in {"personal_deviations", "personal_ranks"}:
        return residuals
    if space == "counts_and_personal":
        return np.column_stack((np.log1p(counts), np.log1p(residuals)))
    if space.startswith("http_profile"):
        http = frame.http_events.to_numpy(dtype=float)
        prior = frame.history_http_events_mean_30.to_numpy(dtype=float)
        # Missing history provides no personalized deviation.
        relative = np.abs(np.log1p(http) - np.log1p(prior))
        relative = np.nan_to_num(relative, nan=0.0)
        return np.column_stack((residuals[:, 0], relative))
    novelty = frame.loc[:, NOVELTY].fillna(0).to_numpy(dtype=float)
    transition = frame.loc[:, SEQUENCE].fillna(0).to_numpy(dtype=float)
    breadth = (
        frame[["http_unique_hosts", "http_unique_urls"]].fillna(0).to_numpy(dtype=float)
    )
    behavior = np.column_stack(
        (novelty / np.maximum(counts, 1), np.log1p(transition), np.log1p(breadth))
    )
    if space == "behavior_personal":
        behavior = np.column_stack((behavior, np.log1p(residuals)))
    return behavior


def rank_columns(train, queries):
    """A percentile map fitted once, on earlier training rows only."""
    ranked = []
    for earlier, value in zip(train.T, queries.T, strict=True):
        ordered = np.sort(earlier)
        low = np.searchsorted(ordered, value, side="left")
        high = np.searchsorted(ordered, value, side="right")
        ranked.append((low + high) / (2 * len(ordered)))
    return np.column_stack(ranked)


def blocks(values):
    return {f"attribute_{i}": values[:, [i]] for i in range(values.shape[1])}


def detector(name, reference, seed):
    if name == "mfiod":
        model = fit_model(reference)
        scales = ",".join(f"{r:.7g}" for r in model.lambdas_)
        return lambda x: chronological_scores(model, x), scales
    if name == "mkmad":

        def predict(x):
            unique, inverse = np.unique(x, axis=0, return_inverse=True)
            return query_scores(reference, unique, sigma=SIGMA)[inverse]

        return predict, str(SIGMA)
    model = MKMADInspiredDetector(
        max_reference_rows=len(reference),
        n_anchors=24,
        n_neighbors=8,
        random_state=seed,
    ).fit(blocks(reference))

    def predict(x):
        unique, inverse = np.unique(x, axis=0, return_inverse=True)
        if len(unique) < 3:
            return model.score_samples(blocks(x))
        return model.score_samples(blocks(unique))[inverse]

    return predict, "24 anchors; 8 neighbours"


def load(root):
    windows = {
        split: pd.read_parquet(
            root / f"splits/1d_{split}.parquet",
            columns=["window_id", "window_start", "window_end", *COLUMNS],
        )
        for split in SPLITS
    }
    for earlier, later in zip(SPLITS, SPLITS[1:], strict=False):
        if windows[earlier].window_end.max() > windows[later].window_start.min():
            raise ValueError("CERT partitions must be chronological")
    ids = pd.concat([frame.window_id for frame in windows.values()], ignore_index=True)
    if ids.duplicated().any():
        raise ValueError("Repeated CERT window identifiers")
    labels = pd.read_parquet(
        root / "labels/window_labels_1d.parquet",
        columns=["window_id", "observable_label", "observable_incident_ids"],
    ).set_index("window_id")
    if not labels.index.is_unique:
        raise ValueError("Repeated label identifiers")
    return windows, labels


def run(root, name, seed, n_ref, spaces=SPACES):
    windows, labels = load(root)
    train = windows["train"]
    ids = subset(len(train), n_ref, seed)
    fingerprint = reference_hash(train, ids)
    candidates = []
    for space in spaces:
        start = perf_counter()
        train_x = matrix(train, space)
        valid_x = matrix(windows["validation"], space)
        ref = train_x[ids]
        uses_ranks = space.endswith("ranks") or space.endswith("rank")
        if uses_ranks:
            ref = rank_columns(train_x, ref)
            valid_x = rank_columns(train_x, valid_x)
        score, settings = detector(name, ref, seed)
        result = score(valid_x)
        threshold = validation_threshold(result, alert_rate=ALERT_RATE)
        meta = dict(
            model=name,
            space=space,
            seed=seed,
            reference_rows=n_ref,
            reference_hash=fingerprint,
            dimensions=train_x.shape[1],
            settings=settings,
        )
        row = dict(
            split="validation",
            **meta,
            **evaluate(windows["validation"], result, labels, threshold),
        )
        row["top_k_hits"] = round(row["top_k_precision"] * row["top_k"])
        row["elapsed_seconds"] = perf_counter() - start
        candidates.append(row)
        print(
            f"{name} {space} validation hits={row['top_k_hits']} "
            f"AP={row['average_precision']:.6g} ({row['elapsed_seconds']:.1f}s)",
            flush=True,
        )
        yield row
    winner = max(
        candidates, key=lambda row: (row["top_k_hits"], row["average_precision"])
    )
    print(f"{name} selected feature space: {winner['space']}", flush=True)
    for chosen in dict.fromkeys(("raw_counts", winner["space"])):
        start = perf_counter()
        train_x = matrix(train, chosen)
        test_x = matrix(windows["test"], chosen)
        ref = train_x[ids]
        if chosen.endswith("ranks") or chosen.endswith("rank"):
            ref = rank_columns(train_x, ref)
            test_x = rank_columns(train_x, test_x)
        score, _ = detector(name, ref, seed)
        control = next(row for row in candidates if row["space"] == chosen)
        evaluated = evaluate(
            windows["test"], score(test_x), labels, control["threshold"]
        )
        row = dict(control, split="test")
        row.update(evaluated)
        row["top_k_hits"] = round(row["top_k_precision"] * row["top_k"])
        row["elapsed_seconds"] = perf_counter() - start
        print(
            f"{name} {chosen} test hits={row['top_k_hits']} "
            f"AP={row['average_precision']:.6g}",
            flush=True,
        )
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument(
        "--model", choices=("mfiod", "mkmad", "inspired"), required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-rows", type=int, default=64)
    parser.add_argument("--spaces", nargs="+", choices=SPACES, default=SPACES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    spaces = tuple(dict.fromkeys(("raw_counts", *args.spaces)))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for row in run(args.cert, args.model, args.seed, args.reference_rows, spaces):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
