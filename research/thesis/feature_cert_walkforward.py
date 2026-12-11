"""CERT daily walk-forward feature selection, with a new-incident test cohort."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from cert_mkmad_chronological import query_scores
from fusion_cert import percentile
from mfiod_followup_cert import chronological_scores, fit_model
from mkmad_cert_followup import unique_query_scores
from temporal_followup import cohort_metrics, prior_scores, read_cert
from thesis_pilot import ema_evidence

from mad.evaluation.classification import validation_threshold
from mad.models.mkmad import MKMADInspiredDetector

SOURCES = ("http", "device", "file", "email", "logon")
CONTEXT = (
    "http_unique_hosts",
    "device_after_hours_events",
    "file_unique_names",
    "email_unique_recipients",
    "logon_new_pc_events",
)
IDENTITY = ("window_id", "user_id", "window_start", "window_end")
COUNTS = tuple(f"{source}_events" for source in SOURCES)
ZSCORES = tuple(f"history_{source}_events_zscore" for source in SOURCES)
STARTS = ("2010-07-01", "2010-09-01", "2010-11-01", "2011-01-01", "2011-03-01")
RATES = (0.005, 0.01, 0.02)


def features(root, frame, web_only=False):
    names = [*COUNTS, *ZSCORES, *CONTEXT, "history_http_events_mean_30"]
    parts = [
        pd.read_parquet(
            root / f"splits/1d_{part}.parquet", columns=["window_id", *names]
        )
        for part in ("train", "validation", "test")
    ]
    full = frame[list(IDENTITY)].merge(
        pd.concat(parts, ignore_index=True),
        on="window_id",
        validate="one_to_one",
        how="left",
    )
    counts = np.log1p(full[list(COUNTS)].astype(float)).to_numpy()
    personal = np.log1p(full[list(ZSCORES)].abs().fillna(0)).to_numpy()
    # An activity channel also incorporates atypical behaviour within that source.
    # Context is compared only with the same user's earlier active windows.
    log_context = np.log1p(full[list(CONTEXT)].astype(float))
    novelty = np.column_stack(
        [prior_scores(log_context[field], full.user_id).to_numpy() for field in CONTEXT]
    )
    rich = np.maximum(personal, np.log1p(novelty))
    result = {
        "activity_counts": counts,
        "personal_deviation": np.round(personal * 8) / 8,
        "personal_with_context": np.round(rich * 8) / 8,
    }
    if web_only:
        relative = (
            (np.log1p(full.http_events) - np.log1p(full.history_http_events_mean_30))
            .abs()
            .fillna(0)
        )
        result = {
            "web_profile": np.column_stack((full[ZSCORES[0]].abs().fillna(0), relative))
        }
    if any(not np.isfinite(matrix).all() for matrix in result.values()):
        raise ValueError("Nonfinite profile feature")
    # Keep raw score resolution for the reference temporal method.
    return result, personal, rich


def data_periods(frame):
    starts = list(pd.to_datetime(STARTS))
    ends = starts[1:] + [frame.window_end.max()]
    for start, end in zip(starts, ends, strict=True):
        cal_start = start - pd.Timedelta(days=45)
        train = frame.window_end.le(cal_start).to_numpy()
        validation = (
            frame.window_start.ge(cal_start) & frame.window_end.le(start)
        ).to_numpy()
        test = (frame.window_start.ge(start) & frame.window_end.le(end)).to_numpy()
        if not (train.any() and validation.any() and test.any()):
            raise ValueError(f"Empty partition at {start}")
        yield start, end, train, validation, test


def new_cohort(frame, positive, selection, start, end):
    matched = positive.loc[
        positive.onset.ge(start)
        & positive.onset.lt(end)
        & positive.window_id.isin(frame.window_id[selection])
    ]
    keep = (
        selection
        & (
            frame.observable_label.eq(0) | frame.window_id.isin(matched.window_id)
        ).to_numpy()
    )
    return matched, keep


def quota(scores, eligible, rate):
    rows = np.flatnonzero(eligible)
    alarms = np.zeros(len(scores), dtype=bool)
    ordered = np.argsort(-scores[rows], kind="stable")
    alarms[rows[ordered[: int(np.ceil(len(rows) * rate))]]] = True
    return alarms


def original_scores(reference, query):
    low = reference.min(axis=0)
    span = np.ptp(reference, axis=0)
    span[span == 0] = 1
    fit = (reference - low) / span
    scaled = (query - low) / span
    blocks = {
        name: fit[:, i : i + 1] for i, name in enumerate(SOURCES[: reference.shape[1]])
    }
    estimator = MKMADInspiredDetector(
        max_reference_rows=len(reference), n_anchors=24, n_neighbors=12, random_state=42
    ).fit(blocks)
    return estimator.score_samples(
        {
            name: scaled[:, i : i + 1]
            for i, name in enumerate(SOURCES[: reference.shape[1]])
        }
    )


def article_scores(reference, query):
    return {
        "mfiod": chronological_scores(fit_model(reference), query),
        "mkmad": unique_query_scores(
            reference, query, lambda ref, x: query_scores(ref, x, 0.30)
        ),
        "inspired": unique_query_scores(reference, query, original_scores),
    }


def temporal(frame, signal):
    ema = ema_evidence(frame, signal / (1 + signal), alpha=0.25)
    lag = pd.Series(ema).groupby(frame.user_id, sort=False).shift().fillna(0).to_numpy()
    return {"peak": signal, "ema": ema}, lag


def candidate_scores(frame, matrix, ref_idx, relevant, validation, signal, trail):
    out = {}
    components = article_scores(matrix[ref_idx], matrix[relevant])
    full_scores = {}
    for model, values in components.items():
        score = np.zeros(len(frame))
        score[relevant] = values
        full_scores[model] = score
    out.update(full_scores)
    p = percentile(signal[validation], signal)
    support = np.mean(
        [
            percentile(a[validation], a)
            for a in (trail, full_scores["mfiod"], full_scores["mkmad"])
        ],
        axis=0,
    )
    out["fusion"] = p + 0.30 * (1 - p) * support
    return out


def evaluate(frame, pos, scores, selection, keep, policy, rate, threshold=None):
    if policy == "quota":
        alarms = quota(scores, selection, rate)
    else:
        alarms = selection & (scores >= threshold)
    row, _ = cohort_metrics(frame, pos, scores, alarms, keep)
    row["issued"] = int(alarms.sum())
    row["marked_windows_alerted"] = int(
        (alarms & keep & frame.observable_label.eq(1).to_numpy()).sum()
    )
    return row


def validation_key(metrics):
    ap = metrics["average_precision"]
    return metrics["incidents_alerted"], float(ap) if np.isfinite(ap) else -1.0


def run(root, reference_rows, seed, web_only=False):
    frame, pos = read_cert(root, "1d")
    representations, personal, rich = features(root, frame, web_only)
    signals = {
        "http_profile": temporal(frame, personal[:, 0]),
        "any_personal": temporal(frame, personal.max(axis=1)),
        "any_context": temporal(frame, rich.max(axis=1)),
    }
    for start, end, train, validation, test in data_periods(frame):
        begin = start - pd.Timedelta(days=45)
        val_pos, val_keep = new_cohort(frame, pos, validation, begin, start)
        test_pos, test_keep = new_cohort(frame, pos, test, start, end)
        print(
            f"{start.date()} validation incidents={val_pos.incident.nunique()} "
            f"test={test_pos.incident.nunique()}",
            flush=True,
        )
        reference = np.sort(
            np.random.default_rng(seed).choice(
                np.flatnonzero(train), reference_rows, replace=False
            )
        )
        candidates = {
            "peak": {},
            "ema": {},
            "mfiod": {},
            "mkmad": {},
            "inspired": {},
            "fusion": {},
        }
        for name, (methods, _) in signals.items():
            for method, score in methods.items():
                candidates[method][name] = score
        for name, matrix in representations.items():
            before = perf_counter()
            variant = {
                "activity_counts": "http_profile",
                "web_profile": "http_profile",
                "personal_deviation": "any_personal",
                "personal_with_context": "any_context",
            }[name]
            (scores, trail) = signals[variant]
            methods = candidate_scores(
                frame,
                matrix,
                reference,
                validation | test,
                validation,
                scores["peak"],
                trail,
            )
            for method, score in methods.items():
                candidates[method][name] = score
            print(f"  {name} {perf_counter() - before:.1f}s", flush=True)

        for method, choices in candidates.items():
            if web_only and method in ("peak", "ema"):
                continue
            by_validation = {
                name: evaluate(
                    frame, val_pos, score, validation, val_keep, "quota", RATES[0]
                )
                for name, score in choices.items()
            }
            winner = max(by_validation, key=lambda n: validation_key(by_validation[n]))
            for name, score in choices.items():
                cutoff = validation_threshold(score[validation], alert_rate=RATES[0])
                context = dict(
                    start=str(start.date()),
                    end=str(end.date()),
                    method=method,
                    representation=name,
                    selected_by_validation=name == winner,
                    validation_incidents=by_validation[name]["incident_count"],
                    validation_incidents_alerted=by_validation[name][
                        "incidents_alerted"
                    ],
                    validation_ap=by_validation[name]["average_precision"],
                )
                for policy, rate in (
                    ("past_threshold", RATES[0]),
                    *(("quota", r) for r in RATES),
                ):
                    yield dict(
                        policy=policy,
                        rate=rate,
                        **context,
                        **evaluate(
                            frame,
                            test_pos,
                            score,
                            test,
                            test_keep,
                            policy,
                            rate,
                            cutoff,
                        ),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument("--reference-rows", default=48, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--web-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    rows = list(run(args.cert, args.reference_rows, args.seed, args.web_only))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
