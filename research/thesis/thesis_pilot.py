"""Paired benchmark and chronological CERT pilots."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from mad.data import load_experiment_splits
from mad.evaluation.classification import evaluate_ranking, validation_threshold
from mad.models.mkmad import MKMADInspiredDetector


def ranking(y, score, threshold=None):
    row = evaluate_ranking(y, score, threshold=threshold)
    t = int(y.sum())
    row["pt"] = float(y[np.argsort(-score, kind="stable")[:t]].mean()) if t else None
    if threshold is not None:
        row["alerts_on_unlabeled"] = int(((score >= threshold) & (y == 0)).sum())
    return row


def ema_evidence(frame, score, alpha=0.25):
    """Update after observing each window, without information from later windows."""
    if frame.duplicated(["user_id", "window_start"]).any():
        raise ValueError("Expected one window per user and timestamp")
    ordered = frame.assign(evidence=score).sort_values(["user_id", "window_start"])
    smoothed = ordered.groupby("user_id")["evidence"].transform(
        lambda series: series.ewm(alpha=alpha, adjust=False).mean()
    )
    return smoothed.reindex(frame.index).to_numpy()


def benchmark(directory):
    datasets = ("hepatitis_2_9", "german_1_14", "cardiotocography_2and3_33")
    for stem in datasets:
        path = directory / f"{stem}_variant1.npz"
        with np.load(path, allow_pickle=False) as data:
            x, y = data["X"], data["y"]
            nominal = data["nominals"] if "nominals" in data else None
        # The existing detector needs two nonempty blocks. Numeric-only data
        # uses a fixed positional split; the paper does not prescribe it.
        has_types = (
            nominal is not None and nominal.any() and (~nominal.astype(bool)).any()
        )
        if has_types and not stem.startswith("cardiotocography"):
            mask = nominal.astype(bool)
        else:
            mask = np.arange(x.shape[1]) < x.shape[1] // 2
        scaled = (x - x.min(axis=0)) / np.where(np.ptp(x, axis=0), np.ptp(x, axis=0), 1)
        if has_types and not stem.startswith("cardiotocography"):
            scaled[:, mask] = x[:, mask]
        blocks = {"first": scaled[:, mask], "second": scaled[:, ~mask]}
        model = MKMADInspiredDetector(random_state=42).fit(blocks)
        score = model.score_samples(blocks)
        yield dict(
            dataset=path.stem,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            model="mkmad_inspired",
            features=x.shape[1],
            grouping="nominal_numeric"
            if has_types and not stem.startswith("cardiotocography")
            else "positional_split",
            **ranking(y, score),
        )


def cert(root, run_mfiod, reference_rows=512, window="1d"):
    splits = ("train", "validation", "test")
    http = load_experiment_splits(root, feature_set="http", window=window)
    lengths = [len(http.X[s]) for s in splits]
    frames = [
        pd.read_parquet(
            root / f"splits/{window}_{s}.parquet",
            columns=["window_id", "user_id", "window_start"],
        )
        for s in splits
    ]
    if any(
        left.window_start.max() >= right.window_start.min()
        for left, right in zip(frames, frames[1:], strict=False)
    ):
        raise ValueError("Splits overlap chronologically")
    frame = pd.concat(frames, ignore_index=True)
    raw = pd.concat([http.X[s] for s in splits], ignore_index=True)
    z = raw["history_http_events_zscore"].abs().fillna(0).to_numpy()
    activity = z / (1 + z)
    risk = ema_evidence(frame, activity)
    chronological = frame.assign(risk=risk).sort_values(["user_id", "window_start"])
    previous_risk = chronological.groupby("user_id").risk.shift()
    previous_risk = previous_risk.reindex(frame.index).fillna(0).to_numpy()
    catalog = pd.read_parquet(
        root / f"labels/window_labels_{window}.parquet",
        columns=[
            "window_id",
            "window_start",
            "observable_label",
            "observable_incident_ids",
        ],
    )
    positive = catalog.loc[catalog.observable_label.eq(1)].copy()
    positive["incident"] = positive.observable_incident_ids.str.split(",")
    positive = positive.explode("incident")
    if positive.incident.isna().any() or positive.incident.eq("").any():
        raise ValueError("A positive window has no incident identifier")
    first = positive.groupby("incident").window_start.min()
    delta = (raw["http_events"] - raw["history_http_events_mean_30"]).abs()
    floor_z = (delta / raw["history_http_events_std_30"].clip(lower=1)).fillna(0)
    cuts = np.cumsum(lengths)[:-1]
    scores = {
        name: np.split(values, cuts)[1:]
        for name, values in {
            "http_count": raw["http_events"].to_numpy(float),
            "http_abs_z": z,
            "http_floor_z": floor_z.to_numpy(),
            "ema_risk": risk,
            "http_score_plus_lagged_risk": 0.75 * activity + 0.25 * previous_risk,
        }.items()
    }
    if run_mfiod:
        from mfiod import MFIOD

        counts = []
        for source in ("http", "device", "file", "email", "logon"):
            data = load_experiment_splits(root, feature_set=source, window=window)
            counts.append(pd.concat(data.X)[f"{source}_events"].to_numpy(float))
        train, val, test = np.split(np.column_stack(counts), cuts)
        ids = np.sort(
            np.random.default_rng(42).choice(len(train), reference_rows, replace=False)
        )
        model = MFIOD(device="cpu", batch_size=128).fit(
            train[ids], nominals=np.zeros(len(counts), dtype=bool)
        )
        print(f"MFIOD scales: {model.lambdas_}", flush=True)
        scores[f"mfiod_inductive_train{reference_rows}"] = [
            model.predict_score(part) for part in (val, test)
        ]
    for name, (val, test) in scores.items():
        threshold = validation_threshold(val)
        for split, score in (("validation", val), ("test", test)):
            y = http.y[split].to_numpy()
            windows = frames[splits.index(split)]
            matched = positive.merge(
                windows[["window_id", "user_id"]].assign(alert=score >= threshold),
                on="window_id",
                validate="many_to_one",
            )
            detected = matched.loc[matched.alert]
            alerts = detected.groupby("incident").window_start.min()
            delay = (alerts - first.reindex(alerts.index)).dt.total_seconds() / 3600 + {
                "1h": 1,
                "4h": 4,
                "1d": 24,
            }[window]
            yield dict(
                model=name,
                split=split,
                observable_users=matched.user_id.nunique(),
                observable_users_detected=detected.user_id.nunique(),
                observable_incidents=matched.incident.nunique(),
                observable_incidents_detected=len(alerts),
                median_delay_from_first_observable_window_start_hours=delay.median(),
                **ranking(y, score, threshold),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmarks", type=Path)
    source.add_argument("--cert", type=Path)
    parser.add_argument("--mfiod", action="store_true")
    parser.add_argument("--reference-rows", type=int, default=512)
    parser.add_argument("--window", choices=("1h", "4h", "1d"), default="1d")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = (
        benchmark(args.benchmarks)
        if args.benchmarks
        else cert(args.cert, args.mfiod, args.reference_rows, args.window)
    )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)
