"""Run spike-priority score fusion on chronological LANL host-hours."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from cert_mkmad_chronological import query_scores
from mfiod_followup_cert import chronological_scores, fit_model, subset
from temporal_followup import prior_scores
from thesis_pilot import ranking

from mad.evaluation.classification import validation_threshold

ALERT_RATE = 0.005
GATE_RATE = 0.004
GAIN = 0.30
ALPHA = 0.25
TRAIN_END = 24
TEST_START = 36
PREFIX_END = 90
LATER = ((124, 138), (294, 307))
COLUMNS = ["h", "host", "dns_count", "flow_count", "label"]


def midrank(calibration, scores):
    """Empirical probability with half weight on tied calibration values."""
    ordered = np.sort(calibration)
    if not len(ordered):
        raise ValueError("Calibration must contain observations")
    lower = np.searchsorted(ordered, scores, side="left")
    upper = np.searchsorted(ordered, scores, side="right")
    return (lower + upper) / (2 * len(ordered))


def bonus(peak, extra):
    """The extra evidence can only spend the space below the maximum rank."""
    return peak + GAIN * (1 - peak) * extra


def spike_gate(peak, composite, cut):
    """Prioritize strong spikes and retain their magnitude order."""
    return np.where(peak >= cut, 1 + np.log1p(peak), composite)


def personal_scores(frame, log_flow):
    # The archived slices have unobserved gaps in between. Reset both states.
    covered = [frame.h.lt(PREFIX_END)]
    covered.extend(
        frame.h.between(start, stop, inclusive="left") for start, stop in LATER
    )
    section = pd.Series(
        np.select(covered, np.arange(len(covered)), default=-1), index=frame.index
    )
    if section.lt(0).any():
        raise ValueError("Found host-hours outside covered sections")
    group = [section, frame.host]
    peak = prior_scores(log_flow, group, limit=30, min_history=5, floor=0.1)
    evidence = peak / (1 + peak)
    state = (
        evidence.groupby(group, sort=False)
        .ewm(alpha=ALPHA, adjust=False)
        .mean()
        .droplevel([0, 1])
        .reindex(frame.index)
    )
    lag = state.groupby(group, sort=False).shift().fillna(0.0)
    return peak.to_numpy(), lag.to_numpy()


def paper_scores(reference, matrix, sigma):
    distinct, inverse = np.unique(matrix, axis=0, return_inverse=True)
    model = fit_model(reference)
    mfiod = chronological_scores(model, distinct)[inverse]
    mkmad = query_scores(reference, distinct, sigma=sigma)[inverse]
    return mfiod, mkmad, model.lambdas_.tolist(), len(distinct)


def score_models(peak, lag, mfiod, mkmad, calibration):
    peak_rank, lag_rank, mfiod_rank, mkmad_rank = [
        midrank(values[calibration], values) for values in (peak, lag, mfiod, mkmad)
    ]
    papers = (mfiod_rank + mkmad_rank) / 2
    extras = (lag_rank + mfiod_rank + mkmad_rank) / 3
    combined = bonus(peak_rank, extras)
    cut = validation_threshold(peak[calibration], alert_rate=GATE_RATE)
    return {
        "peak": peak,
        "lagged_ema": lag,
        "mfiod": mfiod,
        "mkmad": mkmad,
        "papers": papers,
        "peak_history": bonus(peak_rank, lag_rank),
        "peak_papers": bonus(peak_rank, papers),
        "peak_history_papers": combined,
        "gated_peak_history_papers": spike_gate(peak, combined, cut),
    }, cut


def metrics(frame, values, threshold):
    y = frame.label.to_numpy()
    row = ranking(y, values, threshold)
    hits = np.argsort(-values, kind="stable")[: row["top_k"]]
    relevant = frame.loc[y == 1, ["host", "h"]]
    alerts = frame.loc[(y == 1) & (values >= threshold), ["host", "h"]]
    delay_from_first_label = (
        alerts.groupby("host").h.min() + 1 - relevant.groupby("host").h.min()
    )
    row.update(
        top_k_hits=int(y[hits].sum()),
        positive_hosts=int(relevant.host.nunique()),
        top_k_positive_hosts=int(
            frame.iloc[hits].loc[lambda f: f.label.eq(1)].host.nunique()
        ),
        threshold_positive_hosts=int(alerts.host.nunique()),
        median_hours_from_first_labeled_host_window_start=delay_from_first_label.median(),
    )
    return row


def load(raw_root, cache):
    if cache is not None and cache.is_file():
        frame = pd.read_parquet(cache, columns=COLUMNS)
    else:
        from scripts.research_lanl_kernel_pilot import load as prior_load

        frame, _, _ = prior_load(raw_root, prefix=True, extended=True, incoming=True)
        frame = frame[COLUMNS]
        if cache is not None:
            frame.to_parquet(cache, index=False)
    frame = frame.sort_values(["h", "host"]).reset_index(drop=True)
    if frame.duplicated(["h", "host"]).any():
        raise ValueError("Duplicate LANL host-hour")
    if not frame.label.isin([0, 1]).all():
        raise ValueError("Expected complete binary labels")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-rows", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.5)
    args = parser.parse_args()
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("Use new names for metrics and manifest")

    frame = load(args.raw_root, args.cache)
    train = frame.h.lt(TRAIN_END).to_numpy()
    valid = frame.h.between(TRAIN_END, TEST_START, inclusive="left").to_numpy()
    test = frame.h.ge(TEST_START).to_numpy()
    if not min(train.sum(), valid.sum(), test.sum()):
        raise ValueError("Empty split")

    values = np.log1p(frame[["dns_count", "flow_count"]].fillna(0.0).astype(float))
    peak, lag = personal_scores(frame, values["flow_count"])
    matrix = values.to_numpy(dtype=np.float64)
    reference_rows = np.flatnonzero(train)[
        subset(int(train.sum()), args.reference_rows, args.seed)
    ]
    mfiod, mkmad, scales, n_unique = paper_scores(
        matrix[reference_rows], matrix[~train], args.sigma
    )
    evaluation = frame.loc[~train].reset_index(drop=True)
    calibration = valid[~train]
    scores, cut = score_models(peak[~train], lag[~train], mfiod, mkmad, calibration)
    masks = {
        "test_prefix": evaluation.h.between(TEST_START, PREFIX_END, inclusive="left"),
        "test_extended": evaluation.h.ge(TEST_START),
    }
    rows = []
    for model, score in scores.items():
        threshold = validation_threshold(score[calibration], alert_rate=ALERT_RATE)
        for cohort, mask in masks.items():
            rows.append(
                dict(
                    cohort=cohort,
                    model=model,
                    gate_cut=cut,
                    gate_eligible=int((mask & (peak[~train] >= cut)).sum()),
                    **metrics(evaluation.loc[mask], score[mask], threshold),
                )
            )
    reference_ids = frame.loc[reference_rows].apply(
        lambda row: f"{row.h},{row.host}", axis=1
    )
    data = {
        "dataset": "LANL 2015 DNS and NetFlow, includes incoming flows",
        "unit": "one observed host-hour",
        "train": [0, TRAIN_END],
        "calibration": [TRAIN_END, TEST_START],
        "prefix_test": [TEST_START, PREFIX_END],
        "additional_test": LATER,
        "reference_rows": args.reference_rows,
        "seed": args.seed,
        "reference_sha256": hashlib.sha256(
            "\n".join(reference_ids).encode("utf-8")
        ).hexdigest(),
        "mkmad_sigma": args.sigma,
        "mfiod_author_commit": "73902751b8e0108fd88d7e348e4f7ddd4717c994",
        "mfiod_radii": scales,
        "unique_validation_test_inputs": n_unique,
        "alert_rate": ALERT_RATE,
        "gate_rate": GATE_RATE,
        "gain": GAIN,
        "alpha": ALPHA,
        "cut": cut,
        "features": ["log1p(dns_count)", "log1p(flow_count)"],
        "history": (
            "max 30 past observed host-hours, min 5, SD floor 0.1, reset at gaps"
        ),
        "labels": "matched source host-hour in redteam only; measured after scoring",
    }
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)
    with args.manifest.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    print(f"Completed LANL with {n_unique} unique validation/test inputs", flush=True)


if __name__ == "__main__":
    main()
