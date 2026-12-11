"""Evaluate richer LANL host-hour features with past-only chronological splits."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from fusion_lanl import (
    ALERT_RATE,
    ALPHA,
    bonus,
    metrics,
    midrank,
    paper_scores,
    personal_scores,
    score_models,
)
from mfiod_followup_cert import subset
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from temporal_followup import prior_scores

from mad.evaluation.classification import validation_threshold

RAW_FLOW = [
    "flow_count",
    "flow_peers",
    "flow_packets",
    "flow_bytes",
    "flow_ports",
    "flow_incoming",
]
PROTOCOLS = {
    "original_split": (24, 36, ("continuous", "extended")),
    "later_holdout": (36, 90, ("later",)),
}
SOURCE_INTERVALS = ((0, 90), (124, 138), (294, 307))


def section_ids(h):
    choices = [
        h.between(start, stop, inclusive="left") for start, stop in SOURCE_INTERVALS
    ]
    section = np.select(choices, np.arange(len(choices)), default=-1)
    if np.any(section < 0):
        raise ValueError("Unexpected coverage gap")
    return pd.Series(section, index=h.index)


def make_features(frame):
    counts = frame[RAW_FLOW].fillna(0).clip(lower=0).astype(float)
    log = np.log1p(counts)
    exposure = counts.flow_count.clip(lower=1)
    shape = pd.DataFrame(
        {
            "log_flow_count": log.flow_count,
            "log_unique_peers": log.flow_peers,
            "log_bytes_per_flow": np.log1p(counts.flow_bytes / exposure),
            "log_packets_per_flow": np.log1p(counts.flow_packets / exposure),
            "peer_share": (counts.flow_peers / exposure).clip(upper=1),
            "port_share": (counts.flow_ports / exposure).clip(upper=1),
            "inbound_share": (counts.flow_incoming / exposure).clip(upper=1),
        },
        index=frame.index,
    )
    group = [section_ids(frame.h), frame.host]
    past = pd.DataFrame(
        {
            name: prior_scores(shape[name], group, limit=30, min_history=5, floor=0.1)
            for name in (
                "log_flow_count",
                "log_unique_peers",
                "log_bytes_per_flow",
                "inbound_share",
            )
        },
        index=frame.index,
    )
    peak = past.max(axis=1)
    evidence = peak / (1 + peak)
    lag = (
        evidence.groupby(group, sort=False)
        .ewm(alpha=ALPHA, adjust=False)
        .mean()
        .droplevel([0, 1])
        .reindex(frame.index)
        .groupby(group, sort=False)
        .shift()
        .fillna(0)
    )
    context = pd.concat(
        [
            shape[["log_flow_count", "log_unique_peers", "log_bytes_per_flow"]],
            np.log1p(past).add_prefix("prior_abs_z_"),
        ],
        axis=1,
    )
    old_peak, old_lag = personal_scores(frame, log.flow_count)
    return (
        {
            "two_counts": (
                np.log1p(frame[["dns_count", "flow_count"]].fillna(0).astype(float)),
                old_peak,
                old_lag,
            ),
            "rich_volume": (log, peak.to_numpy(), lag.to_numpy()),
            "personal_shape": (context, peak.to_numpy(), lag.to_numpy()),
        },
        old_peak,
        old_lag,
    )


def svm_scores(train, queries, sample_count, seed):
    scale = StandardScaler().fit(train)
    x = scale.transform(train[subset(len(train), sample_count, seed)])
    detector = OneClassSVM(gamma=1 / x.shape[1], nu=0.01).fit(x)
    scores = np.empty(len(queries))
    for start in range(0, len(queries), 2048):
        batch = slice(start, start + 2048)
        scores[batch] = -detector.decision_function(scale.transform(queries[batch]))
    return scores


def screen_then_rank(screen, rank, calibration, screen_rate=0.05):
    """Allocate the first tier to items in a fixed, earlier calibrated screen."""
    eligible = screen >= validation_threshold(
        screen[calibration], alert_rate=screen_rate
    )
    return np.where(eligible, 1 + rank, midrank(screen[calibration], screen)), eligible


def evaluate_protocol(
    frame,
    spaces,
    old_peak,
    old_lag,
    protocol,
    reference_rows,
    seed,
    sigma,
    paper_scorer=paper_scores,
):
    train_end, calibration_end, cohort_names = PROTOCOLS[protocol]
    train = frame.h.lt(train_end).to_numpy()
    validation = frame.h.between(
        train_end, calibration_end, inclusive="left"
    ).to_numpy()
    queries = frame.h.ge(train_end).to_numpy()
    calibration = validation[queries]
    seen = frame.loc[queries].reset_index(drop=True)
    mask = {
        "continuous": seen.h.between(calibration_end, 90, inclusive="left").to_numpy(),
        "extended": seen.h.ge(calibration_end).to_numpy(),
        "later": seen.h.ge(124).to_numpy(),
    }
    fit_ids = np.flatnonzero(train)[subset(int(train.sum()), reference_rows, seed)]
    ref_id = "\n".join(
        f"{h},{host}"
        for h, host in frame.loc[fit_ids, ["h", "host"]].itertuples(index=False)
    )
    fingerprint = hashlib.sha256(ref_id.encode()).hexdigest()
    rows = []
    parameters = {}
    svm = {}
    for space, (features, peak, lag) in spaces.items():
        started = perf_counter()
        values = features.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite inputs in {space}")
        svm[space] = svm_scores(values[train], values[queries], 1500, seed)
        first, second, scales, n_unique = paper_scores(
            values[fit_ids], values[queries], sigma
        )
        scores, _ = score_models(
            peak[queries], lag[queries], first, second, calibration
        )
        scores["ocsvm"] = svm[space]
        ranks = {
            k: midrank(scores[k][calibration], scores[k])
            for k in ("mfiod", "mkmad", "ocsvm", "lagged_ema")
        }
        extras = (ranks["mfiod"] + ranks["mkmad"] + ranks["lagged_ema"]) / 3
        scores["ocsvm_bonus_both_ema"] = bonus(ranks["ocsvm"], extras)
        for side in ("mfiod", "mkmad"):
            rerank = 0.8 * ranks["ocsvm"] + 0.2 * ranks[side]
            scores[f"ocsvm_screen_{side}"], eligible = screen_then_rank(
                svm[space], rerank, calibration
            )
        for cohort in cohort_names:
            evaluation = seen.loc[mask[cohort]]
            for model, score in scores.items():
                cut = validation_threshold(score[calibration], alert_rate=ALERT_RATE)
                row = metrics(evaluation, score[mask[cohort]], cut)
                ranked_labels = evaluation.label.to_numpy()[
                    np.argsort(-score[mask[cohort]], kind="stable")
                ]
                row.update(
                    hits_top_1pct=int(
                        ranked_labels[: int(np.ceil(len(evaluation) * 0.01))].sum()
                    ),
                    hits_top_2pct=int(
                        ranked_labels[: int(np.ceil(len(evaluation) * 0.02))].sum()
                    ),
                )
                true_alerts = int(
                    (
                        (score[mask[cohort]] >= cut) & evaluation.label.eq(1).to_numpy()
                    ).sum()
                )
                rows.append(
                    dict(
                        protocol=protocol,
                        cohort=cohort,
                        space=space,
                        model=model,
                        threshold_hits=true_alerts,
                        screen_candidate_count=int(eligible[mask[cohort]].sum()),
                        **row,
                    )
                )
        parameters[space] = dict(
            features=list(features.columns),
            mfiod_scales=scales,
            unique_queries=n_unique,
            seconds=round(perf_counter() - started, 2),
        )
        print(f"{protocol} {space}: {parameters[space]}", flush=True)

    for cohort in cohort_names:
        evaluation = seen.loc[mask[cohort]]
        for name, old in {
            "peak": old_peak[queries],
            "lagged_ema": old_lag[queries],
        }.items():
            cut = validation_threshold(old[calibration], alert_rate=ALERT_RATE)
            row = metrics(evaluation, old[mask[cohort]], cut)
            true_alerts = int(
                ((old[mask[cohort]] >= cut) & evaluation.label.eq(1).to_numpy()).sum()
            )
            rows.append(
                dict(
                    protocol=protocol,
                    cohort=cohort,
                    space="old_flow_count",
                    model=name,
                    threshold_hits=true_alerts,
                    **row,
                )
            )
    return rows, dict(
        train_end=train_end,
        calibration_end=calibration_end,
        reference_sha256=fingerprint,
        partitions=dict(
            train=int(train.sum()),
            calibration=int(calibration.sum()),
            **{k: int(mask[k].sum()) for k in cohort_names},
        ),
        known_marked_validation=int(seen.label[calibration].sum()),
        feature_spaces=parameters,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-rows", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--accelerated", action="store_true")
    parser.add_argument("--round-step", type=float, default=0.0)
    args = parser.parse_args()
    if args.output.exists() or args.manifest.exists():
        parser.error("Use unused result paths")
    if args.cache.exists():
        frame = pd.read_parquet(args.cache)
    else:
        from scripts.research_lanl_kernel_pilot import load

        frame, _, _ = load(args.raw_root, prefix=True, extended=True, incoming=True)
        frame.to_parquet(args.cache, index=False)
    frame = frame.sort_values(["h", "host"]).reset_index(drop=True)
    if frame.duplicated(["h", "host"]).any():
        raise ValueError("Each host-hour must be unique")
    scorer = paper_scores
    if args.accelerated:
        from feature_lanl_fast import paper_scores as scorer
    spaces, old_peak, old_lag = make_features(frame)
    if not np.isfinite(args.round_step) or args.round_step < 0:
        parser.error("--round-step must be finite and nonnegative")
    if args.round_step:
        spaces = {
            name: ((features / args.round_step).round() * args.round_step, peak, lag)
            for name, (features, peak, lag) in spaces.items()
        }
    rows, parameters = evaluate_protocol(
        frame,
        spaces,
        old_peak,
        old_lag,
        args.protocol,
        args.reference_rows,
        args.seed,
        args.sigma,
        scorer,
    )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)
    with args.manifest.open("x", encoding="utf-8") as stream:
        json.dump(
            dict(
                protocol=args.protocol,
                reference_rows=args.reference_rows,
                seed=args.seed,
                sigma=args.sigma,
                mfiod_engine="batched" if args.accelerated else "author",
                feature_rounding_step=args.round_step,
                alert_rate=ALERT_RATE,
                observed_intervals=SOURCE_INTERVALS,
                **parameters,
            ),
            stream,
            indent=2,
        )


if __name__ == "__main__":
    main()
