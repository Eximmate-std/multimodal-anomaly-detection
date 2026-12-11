"""Chronological follow-up of daily and seasonal CERT trust scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from thesis_pilot import ema_evidence, ranking

from mad.evaluation.classification import validation_threshold

SPLITS = ("train", "validation", "test")
ALPHA = 0.25
RATE = 0.005
CALIBRATION_DAYS = 60
BURN_IN_DAYS = 90


def read_cert(root, window):
    columns = [
        "window_id",
        "user_id",
        "window_start",
        "window_end",
        "http_events",
        "history_http_events_zscore",
    ]
    frames = [
        pd.read_parquet(root / f"splits/{window}_{s}.parquet", columns=columns).assign(
            split=s
        )
        for s in SPLITS
    ]
    if any(
        left.window_end.max() > right.window_start.min()
        for left, right in zip(frames, frames[1:], strict=False)
    ):
        raise ValueError("Chronological splits overlap")
    frame = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["window_start", "window_id"])
        .reset_index(drop=True)
    )
    if frame.window_id.duplicated().any():
        raise ValueError("Duplicate window_id")
    labels = pd.read_parquet(
        root / f"labels/window_labels_{window}.parquet",
        columns=["window_id", "observable_label", "observable_incident_ids"],
    )
    frame = frame.merge(labels, on="window_id", validate="one_to_one", how="left")
    if not frame.observable_label.isin([0, 1]).all():
        raise ValueError("Expected complete binary alignment of observable labels")
    positive = frame.loc[
        frame.observable_label.eq(1),
        [
            "window_id",
            "user_id",
            "window_start",
            "window_end",
            "split",
            "observable_incident_ids",
        ],
    ].copy()
    positive["incident"] = positive.pop("observable_incident_ids").str.split(",")
    positive = positive.explode("incident")
    if positive.incident.isna().any() or positive.incident.eq("").any():
        raise ValueError("Positive window with missing incident identifier")
    positive["onset"] = positive.groupby("incident").window_start.transform("min")
    return frame, positive


def prior_scores(values, grouping, limit=30, min_history=5, floor=0.1):
    """Previous active windows only, with bounded memory per profile."""
    per_profile = values.groupby(grouping, sort=False, dropna=False)
    count = per_profile.cumcount().clip(upper=limit)
    total = per_profile.cumsum()
    total_before = total - values
    total_outside = total.groupby(grouping, sort=False, dropna=False).shift(limit + 1)
    total_before = total_before - total_outside.fillna(0)
    square = values.pow(2)
    square_total = square.groupby(grouping, sort=False, dropna=False).cumsum()
    square_outside = square_total.groupby(grouping, sort=False, dropna=False).shift(
        limit + 1
    )
    square_before = square_total - square - square_outside.fillna(0)
    n = count.where(count >= min_history)
    mean = total_before / n
    variance = (square_before - total_before * mean) / (n - 1)
    return ((values - mean).abs() / variance.clip(lower=floor**2).pow(0.5)).fillna(0)


def with_ema(frame, score):
    values = score.to_numpy(dtype=float)
    return ema_evidence(frame, values / (1 + values), alpha=ALPHA)


def models(frame, window):
    base = frame.history_http_events_zscore.abs().fillna(0)
    yield "active30_abs_z", base.to_numpy()
    yield "active30_ema", with_ema(frame, base)
    if window == "1d":
        counts = frame.http_events
        train = frame.split.eq("train")
        profile = (
            frame.loc[train]
            .groupby("user_id")
            .http_events.agg(["count", "mean", "std"])
        )
        sufficient = frame.user_id.map(profile["count"]).ge(5)
        mean = frame.user_id.map(profile["mean"]).where(
            sufficient, counts[train].mean()
        )
        std = frame.user_id.map(profile["std"]).where(sufficient, counts[train].std())
        frozen = ((counts - mean).abs() / std.clip(lower=1)).where(~train, base)
        yield "train_frozen_abs_z", frozen.to_numpy()
        yield "train_frozen_ema", with_ema(frame, frozen)
    else:
        values = np.log1p(frame.http_events.astype(float))
        pooled = prior_scores(values, frame.user_id)
        seasonal = prior_scores(
            values,
            [
                frame.user_id,
                frame.window_start.dt.hour,
                frame.window_start.dt.dayofweek.ge(5),
            ],
        )
        yield "log_active30_z", pooled.to_numpy()
        yield "log_active30_ema", with_ema(frame, pooled)
        yield "log_seasonal30_z", seasonal.to_numpy()
        yield "log_seasonal30_ema", with_ema(frame, seasonal)


def replay_months(frame):
    """Calibrate before each month using past scores only."""
    first = frame.window_start.min().normalize() + pd.Timedelta(days=BURN_IN_DAYS)
    boundaries = pd.date_range(first, frame.window_start.max(), freq="MS")
    for start in boundaries:
        end = start + pd.offsets.MonthBegin()
        calibration = frame.window_start.between(
            start - pd.Timedelta(days=CALIBRATION_DAYS), start, inclusive="left"
        )
        evaluation = frame.window_start.between(start, end, inclusive="left")
        if not calibration.any() or not evaluation.any():
            raise ValueError("Empty replay month or calibration")
        yield start, end, calibration, evaluation


def cohort_metrics(frame, observations, scores, alarms, keep):
    y = frame.observable_label.to_numpy(dtype=np.int8)
    hits = observations.loc[observations.window_id.isin(frame.window_id[alarms & keep])]
    first = hits.groupby("incident").window_end.min()
    start = observations.groupby("incident").onset.min()
    delay = (first - start.reindex(first.index)).dt.total_seconds() / 3600
    alerts_on_unlabelled = int(np.sum(alarms & keep & (y == 0)))
    metrics = ranking(y[keep], scores[keep])
    k = metrics["top_k"]
    # ranking() breaks ties by the time and window ID order established by read_cert().
    top = frame.window_id[keep].iloc[np.argsort(-scores[keep], kind="stable")[:k]]
    incidents = observations.incident.nunique()
    users = observations.user_id.nunique()
    metrics.update(
        threshold_alerts=int(np.sum(alarms & keep)),
        threshold_on_unlabelled=alerts_on_unlabelled,
        threshold_recall=float(np.sum(alarms & keep & (y == 1)) / y[keep].sum())
        if y[keep].sum()
        else None,
        incident_count=incidents,
        incidents_alerted=len(first),
        incident_recall=len(first) / incidents if incidents else None,
        top_k_incidents=observations.loc[
            observations.window_id.isin(top), "incident"
        ].nunique(),
        observable_users=users,
        users_alerted=hits.user_id.nunique(),
        observable_user_recall=hits.user_id.nunique() / users if users else None,
        median_delay_hours=delay.median(),
    )
    return metrics, delay


def fixed_cohorts(frame, positive, scores):
    cal = frame.split.eq("validation").to_numpy()
    test = frame.split.eq("test").to_numpy()
    test_first = frame.window_start[test].min()
    test_pos = positive.loc[positive.split.eq("test")]
    new = test_pos.loc[test_pos.onset.ge(test_first)]
    new_keep = (
        test
        & (
            frame.observable_label.eq(0) | frame.window_id.isin(new.window_id)
        ).to_numpy()
    )
    for model, score in scores.items():
        threshold = validation_threshold(score[cal], alert_rate=RATE)
        alarms = score >= threshold
        for cohort, pos, keep in [
            ("test_all", test_pos, test),
            ("test_new_only", new, new_keep),
        ]:
            row, _ = cohort_metrics(frame, pos, score, alarms, keep)
            yield dict(protocol=cohort, model=model, threshold=threshold, **row)


def replay_cohorts(frame, positive, scores):
    keep = np.zeros(len(frame), dtype=bool)
    alarms = {model: np.zeros(len(frame), dtype=bool) for model in scores}
    parts = []
    for start, end, calibration, evaluation in replay_months(frame):
        # Known continuations are excluded from this evaluation, after score and
        # cutoff computation. They never become negatives in the onset cohort.
        pos = positive.loc[
            positive.onset.between(start, end, inclusive="left")
            & positive.window_start.between(start, end, inclusive="left")
        ]
        parts.append(pos)
        keep |= (
            evaluation
            & (frame.observable_label.eq(0) | frame.window_id.isin(pos.window_id))
        ).to_numpy()
        for model, score in scores.items():
            cut = validation_threshold(score[calibration], alert_rate=RATE)
            alarms[model][evaluation] = score[evaluation] >= cut
    cohort = pd.concat(parts, ignore_index=True)
    delays = {}
    rows = []
    for model, score in scores.items():
        stats, delays[model] = cohort_metrics(frame, cohort, score, alarms[model], keep)
        rows.append(dict(protocol="monthly_new_onset", model=model, **stats))
    return rows, delays


def compare_delays(left, right, protocol, baseline, candidate):
    delta = right - left
    shared = delta.dropna()
    return dict(
        protocol=protocol,
        baseline=baseline,
        candidate=candidate,
        both_alerted=len(shared),
        candidate_only=len(right.index.difference(left.index)),
        baseline_only=len(left.index.difference(right.index)),
        earlier=int(shared.lt(0).sum()),
        tied=int(shared.eq(0).sum()),
        later=int(shared.gt(0).sum()),
        median_candidate_minus_baseline_hours=shared.median(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--window", choices=("1d", "4h"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-output", type=Path, required=True)
    args = parser.parse_args()
    frame, pos = read_cert(args.cert, args.window)
    scores = dict(models(frame, args.window))
    rows = list(fixed_cohorts(frame, pos, scores))
    comparisons = [("active30_abs_z", "active30_ema")]
    if args.window == "1d":
        comparisons.append(("train_frozen_abs_z", "train_frozen_ema"))
        replay_models = {key: scores[key] for key in ("active30_abs_z", "active30_ema")}
    else:
        comparisons.extend(
            [
                ("log_active30_z", "log_seasonal30_z"),
                ("log_seasonal30_z", "log_seasonal30_ema"),
            ]
        )
        replay_models = scores
    replay, delays = replay_cohorts(frame, pos, replay_models)
    paired = []
    cal = frame.split.eq("validation").to_numpy()
    test = frame.split.eq("test").to_numpy()
    fixed_pos = pos.loc[pos.split.eq("test")]
    for left, right in comparisons:
        first_at_test = [
            cohort_metrics(
                frame,
                fixed_pos,
                scores[m],
                scores[m] >= validation_threshold(scores[m][cal], alert_rate=RATE),
                test,
            )[1]
            for m in (left, right)
        ]
        paired.append(compare_delays(*first_at_test, "test_all", left, right))
        if left in delays and right in delays:
            paired.append(
                compare_delays(
                    delays[left], delays[right], "monthly_new_onset", left, right
                )
            )
    for path, data in [(args.output, rows + replay), (args.paired_output, paired)]:
        with path.open("x", encoding="utf-8", newline="") as stream:
            pd.DataFrame(data).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
