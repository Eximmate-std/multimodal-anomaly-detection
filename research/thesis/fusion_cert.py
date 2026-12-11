"""Evaluate peak-first CERT fusion with strictly past-only score calibration."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from cert_mkmad_chronological import query_scores
from mfiod_followup_cert import chronological_scores, fit_model
from mkmad_cert_followup import unique_query_scores
from temporal_followup import (
    ALPHA,
    CALIBRATION_DAYS,
    RATE,
    cohort_metrics,
    compare_delays,
    read_cert,
    replay_months,
)
from thesis_pilot import ema_evidence

from mad.evaluation.classification import validation_threshold

SOURCES = ("http", "device", "file", "email", "logon")
PEAK_RATE = 0.004
BONUS = 0.30
SIGMA = 0.30


def percentile(reference, scores):
    """Empirical fraction below a score, assigning half weight to ties."""
    ordered = np.sort(reference)
    left = np.searchsorted(ordered, scores, side="left")
    right = np.searchsorted(ordered, scores, side="right")
    return (left + right) / (2 * len(ordered))


def overload_peak(raw, ordinary, gate):
    """Make every gated peak outrank every below-gate case."""
    return np.where(raw >= gate, 1 + np.log1p(raw), ordinary)


def lagged_history(frame, peak):
    """Return original EMA and its previous-window state for each user."""
    ema = ema_evidence(frame, peak / (1 + peak), alpha=ALPHA)
    return ema, pd.Series(ema).groupby(frame.user_id, sort=False).shift().fillna(
        0
    ).to_numpy()


def determine_scores(peak, lag, ema, paper_a, paper_b, calibration):
    """Calibrate scales on background scores. Labels never enter this function."""
    signals = [peak, lag, paper_a, paper_b]
    p, memory, first, second = [percentile(a[calibration], a) for a in signals]
    papers = (first + second) / 2
    support = (memory + first + second) / 3
    gate = validation_threshold(peak[calibration], alert_rate=PEAK_RATE)
    return {
        "current_peak": peak,
        "historical_ema": ema,
        "mfiod": paper_a,
        "mkmad": paper_b,
        "equal_weight": (p + memory + first + second) / 4,
        "bounded_history": p + BONUS * (1 - p) * memory,
        "bounded_papers": p + BONUS * (1 - p) * papers,
        "bounded_all": p + BONUS * (1 - p) * support,
        "peak_gate_history": overload_peak(
            peak, (1 - BONUS) * p + BONUS * memory, gate
        ),
        "peak_gate_papers": overload_peak(peak, (1 - BONUS) * p + BONUS * papers, gate),
        "peak_gate_all": overload_peak(peak, (1 - BONUS) * p + BONUS * support, gate),
    }


def fit_articles(matrix, fit_mask, score_mask, frame, seed, reference_rows):
    """Fit on past rows and score all later queries against those same rows."""
    eligible = np.flatnonzero(fit_mask)
    if len(eligible) < reference_rows:
        raise ValueError("Insufficient reference history")
    ids = np.sort(
        np.random.default_rng(seed).choice(eligible, reference_rows, replace=False)
    )
    reference = matrix[ids]
    queries = matrix[score_mask]
    if not np.isfinite(reference).all() or not np.isfinite(queries).all():
        raise ValueError("Expected finite count features")
    before = perf_counter()
    model = fit_model(reference)
    first = np.full(len(frame), np.nan)
    second = first.copy()
    first[score_mask] = chronological_scores(model, queries)
    second[score_mask] = unique_query_scores(
        reference, queries, lambda ref, x: query_scores(ref, x, SIGMA)
    )
    fingerprint = hashlib.sha256(
        "\n".join(frame.window_id.iloc[ids]).encode()
    ).hexdigest()
    fit = dict(
        reference_size=reference_rows,
        seed=seed,
        last_eligible_training_close=frame.loc[fit_mask, "window_end"]
        .max()
        .isoformat(),
        reference_sha256=fingerprint,
        mfiod_scales=model.lambdas_.tolist(),
        mkmad_sigma=SIGMA,
        article_seconds=perf_counter() - before,
    )
    print(
        f"Finished article scores for {len(queries):,} windows "
        f"in {fit['article_seconds']:.1f}s",
        flush=True,
    )
    return first, second, fit


def exact_alarms(scores, selection):
    ids = np.flatnonzero(selection)
    ranked = ids[np.argsort(-scores[ids], kind="stable")]
    result = np.zeros(len(scores), dtype=bool)
    result[ranked[: int(np.ceil(len(ids) * RATE))]] = True
    return result


def publish(frame, positive, keep, model, scores, alarms, protocol, policy, window):
    row, delays = cohort_metrics(frame, positive, scores, alarms, keep)
    return dict(
        window=window,
        protocol=protocol,
        alert_policy=policy,
        model=model,
        issued_alerts_in_full_queue=int(alarms.sum()),
        **row,
    ), delays


def evaluate_fixed(frame, pos, peak, lag, ema, matrix, seed, n, window):
    train = frame.split.eq("train").to_numpy()
    cal = frame.split.eq("validation").to_numpy()
    test = frame.split.eq("test").to_numpy()
    first, second, config = fit_articles(matrix, train, cal | test, frame, seed, n)
    scores = determine_scores(peak, lag, ema, first, second, cal)
    test_pos = pos.loc[pos.split.eq("test")]
    rows = []
    for model, score in scores.items():
        cutoff = validation_threshold(score[cal], alert_rate=RATE)
        for policy, alarms in (
            ("past_only_threshold", test & (score >= cutoff)),
            ("exact_budget_diagnostic", exact_alarms(score, test)),
        ):
            row, _ = publish(
                frame,
                test_pos,
                test,
                model,
                score,
                alarms,
                "fixed_test",
                policy,
                window,
            )
            rows.append(row)
    return rows, [], config


def evaluate_replay(frame, pos, peak, lag, ema, matrix, seed, n, window):
    months = list(replay_months(frame))
    calibration_start = months[0][0] - pd.Timedelta(days=CALIBRATION_DAYS)
    train = frame.window_end.le(calibration_start).to_numpy()
    score_mask = frame.window_start.ge(calibration_start).to_numpy()
    first, second, config = fit_articles(matrix, train, score_mask, frame, seed, n)
    rows = []
    parts = []
    keep = np.zeros(len(frame), dtype=bool)
    pooled = {}
    chronological = {}
    exact = {}
    for start, end, cal, period in months:
        cal = (cal & frame.window_end.le(start)).to_numpy()
        period = period.to_numpy()
        scores = determine_scores(peak, lag, ema, first, second, cal)
        eligible = pos.loc[
            pos.onset.between(start, end, inclusive="left")
            & pos.window_start.between(start, end, inclusive="left")
        ]
        parts.append(eligible)
        keep |= (
            period
            & (
                frame.observable_label.eq(0) | frame.window_id.isin(eligible.window_id)
            ).to_numpy()
        )
        for model, score in scores.items():
            pooled.setdefault(model, np.zeros(len(frame)))[period] = score[period]
            chronological.setdefault(model, np.zeros(len(frame), dtype=bool))
            exact.setdefault(model, np.zeros(len(frame), dtype=bool))
            cutoff = validation_threshold(score[cal], alert_rate=RATE)
            chronological[model] |= period & (score >= cutoff)
            exact[model] |= exact_alarms(score, period)
    eligible = pd.concat(parts, ignore_index=True)
    paired = []
    for policy, decisions in (
        ("past_only_threshold", chronological),
        ("exact_budget_diagnostic", exact),
    ):
        delays = {}
        for model, score in pooled.items():
            row, delays[model] = publish(
                frame,
                eligible,
                keep,
                model,
                score,
                decisions[model],
                "monthly_new_onset",
                policy,
                window,
            )
            rows.append(row)
        for model in (
            "historical_ema",
            "bounded_all",
            "peak_gate_history",
            "peak_gate_papers",
            "peak_gate_all",
        ):
            paired.append(
                compare_delays(
                    delays["current_peak"], delays[model], policy, "current_peak", model
                )
            )
    return rows, paired, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument("--window", choices=("1d", "4h"), default="1d")
    parser.add_argument("--protocol", choices=("fixed", "replay"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-rows", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-output", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.protocol == "replay" and args.paired_output is None:
        parser.error("--paired-output is required for replay")
    paths = [
        p for p in (args.output, args.paired_output, args.manifest) if p is not None
    ]
    if len(paths) != len(set(paths)) or any(p.exists() for p in paths):
        parser.error("Use distinct new output paths")
    frame, pos = read_cert(args.cert, args.window)
    features = [f"{s}_events" for s in SOURCES]
    counts = pd.concat(
        [
            pd.read_parquet(
                args.cert / f"splits/{args.window}_{s}.parquet",
                columns=["window_id", *features],
            )
            for s in ("train", "validation", "test")
        ],
        ignore_index=True,
    )
    matrix = (
        frame[["window_id"]]
        .merge(counts, on="window_id", how="left", validate="one_to_one")[features]
        .to_numpy(dtype=float)
    )
    peak = frame.history_http_events_zscore.abs().fillna(0).to_numpy(dtype=float)
    ema, lag = lagged_history(frame, peak)
    run = evaluate_replay if args.protocol == "replay" else evaluate_fixed
    rows, paired, config = run(
        frame, pos, peak, lag, ema, matrix, args.seed, args.reference_rows, args.window
    )
    for path, values in ((args.output, rows), (args.paired_output, paired)):
        if path is not None:
            with path.open("x", encoding="utf-8", newline="") as stream:
                pd.DataFrame(values).to_csv(stream, index=False)
    with args.manifest.open("x", encoding="utf-8") as stream:
        json.dump(
            dict(
                window=args.window,
                protocol=args.protocol,
                detector_features=features,
                alert_rate=RATE,
                priority_gate_rate=PEAK_RATE,
                bonus=BONUS,
                ema_alpha=ALPHA,
                **config,
            ),
            stream,
            indent=2,
        )


if __name__ == "__main__":
    main()
