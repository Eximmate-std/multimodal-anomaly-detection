"""Diagnose HTTP-only Elliptic Envelope on CERT Stage 2 windows.

Exports per-window scores and scenario metadata separately from model inputs,
plus feature-level distribution and dependence diagnostics.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import mannwhitneyu

from mad.data import load_experiment_splits, prepare_matrices
from mad.evaluation.classification import evaluate_ranking, validation_threshold
from mad.models.classical import (
    anomaly_scores,
    deterministic_subsample,
    make_detector,
)

ROOT = Path(__file__).resolve().parents[1]
WINDOW_NAMES = ("1h", "4h", "1d")
DEFAULT_SEEDS = (17, 42, 2025)


def _dense(matrix: object) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Preprocessed matrix must be finite and two-dimensional")
    return values


def _git_revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _load_window_metadata(
    model_ready: Path,
    window: str,
    split: str,
    expected_labels: np.ndarray,
) -> pd.DataFrame:
    split_path = model_ready / "splits" / f"{window}_{split}.parquet"
    labels_path = model_ready / "labels" / f"window_labels_{window}.parquet"
    index = pd.read_parquet(
        split_path, columns=["window_id", "window_start", "window_end"]
    )
    labels = pd.read_parquet(
        labels_path,
        columns=[
            "window_id",
            "observable_label",
            "incident_overlap",
            "observable_scenarios",
            "observable_event_count",
        ],
    )
    metadata = index.merge(
        labels,
        on="window_id",
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )
    if len(metadata) != len(index) or not metadata["_merge"].eq("both").all():
        raise ValueError(f"{window}/{split}: metadata-label join is incomplete")
    metadata = metadata.drop(columns="_merge")
    observed = metadata["observable_label"].to_numpy(dtype=np.int8)
    if not np.array_equal(observed, expected_labels):
        raise ValueError(
            f"{window}/{split}: labels are not aligned with the experiment loader"
        )
    return metadata


def _scenario_breakdown(
    predictions: pd.DataFrame, *, window: str, seed: int
) -> list[dict[str, Any]]:
    positives = predictions.loc[predictions["observable_label"].eq(1)]
    rows: list[dict[str, Any]] = []
    for scenario in ("1", "2", "3"):
        mask = (
            positives["observable_scenarios"]
            .fillna("")
            .astype(str)
            .map(
                lambda value, scenario=scenario: (
                    scenario in {part.strip() for part in value.split(",")}
                )
            )
        )
        subset = positives.loc[mask]
        rows.append(
            {
                "window": window,
                "seed": seed,
                "scenario": scenario,
                "positive_windows": int(len(subset)),
                "detected_in_top_k": int(subset["selected_top_k"].sum()),
                "recall_at_global_top_k": (
                    float(subset["selected_top_k"].mean()) if len(subset) else None
                ),
                "mean_anomaly_score": (
                    float(subset["anomaly_score"].mean()) if len(subset) else None
                ),
            }
        )
    return rows


def _feature_audit(
    features: pd.DataFrame, labels: np.ndarray, *, window: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    positive = labels == 1
    negative = labels == 0
    if not positive.any() or not negative.any():
        raise ValueError("Feature audit requires positive and unlabeled test rows")

    rows: list[dict[str, Any]] = []
    for name in features.columns:
        values = pd.to_numeric(features[name], errors="coerce")
        pos = values[positive].dropna().to_numpy(dtype=np.float64)
        neg = values[negative].dropna().to_numpy(dtype=np.float64)
        if pos.size and neg.size:
            test = mannwhitneyu(pos, neg, alternative="two-sided")
            rank_biserial = float(2.0 * test.statistic / (pos.size * neg.size) - 1.0)
            p_value = float(test.pvalue)
        else:
            rank_biserial = None
            p_value = None
        rows.append(
            {
                "window": window,
                "feature": name,
                "missing_fraction": float(values.isna().mean()),
                "n_unique": int(values.nunique(dropna=True)),
                "is_constant": bool(values.nunique(dropna=True) <= 1),
                "positive_n": int(pos.size),
                "unlabeled_n": int(neg.size),
                "positive_mean": float(np.mean(pos)) if pos.size else None,
                "positive_median": float(np.median(pos)) if pos.size else None,
                "unlabeled_mean": float(np.mean(neg)) if neg.size else None,
                "unlabeled_median": float(np.median(neg)) if neg.size else None,
                "mann_whitney_p_uncorrected": p_value,
                "rank_biserial_effect": rank_biserial,
            }
        )

    numeric = features.apply(pd.to_numeric, errors="coerce")
    correlations = numeric.corr(method="spearman")
    correlations.index.name = "feature"
    return pd.DataFrame(rows), correlations


def run(args: argparse.Namespace) -> Path:
    model_ready = args.model_ready_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    feature_audits: list[pd.DataFrame] = []
    run_records: list[dict[str, Any]] = []

    for window in args.windows:
        print(f"[http-ee-diagnostic] Loading HTTP features for {window}", flush=True)
        data = load_experiment_splits(
            model_ready,
            target="observable_label",
            feature_set="http",
            include_ldap=False,
            window=window,
        )
        matrices = prepare_matrices(data)
        X = {
            split: _dense(matrices.X[split])
            for split in ("train", "validation", "test")
        }
        raw_features = {
            split: data.X[split].reset_index(drop=True)
            for split in ("validation", "test")
        }
        metadata = {
            split: _load_window_metadata(model_ready, window, split, matrices.y[split])
            for split in ("validation", "test")
        }
        feature_audit, correlation = _feature_audit(
            raw_features["test"], matrices.y["test"], window=window
        )
        feature_audits.append(feature_audit)
        correlation.to_csv(output_dir / f"http_feature_spearman_{window}.csv")

        for seed in args.seeds:
            record: dict[str, Any] = {
                "window": window,
                "target": "observable_label",
                "feature_set": "http",
                "model": "elliptic_envelope",
                "seed": seed,
            }
            try:
                spec = make_detector(
                    "elliptic_envelope",
                    random_state=seed,
                    elliptic_max_train_rows=args.max_train_rows,
                )
                X_fit = deterministic_subsample(
                    X["train"],
                    max_rows=spec.max_train_rows,
                    random_state=seed,
                )
                started = time.perf_counter()
                spec.estimator.fit(X_fit)
                fit_seconds = time.perf_counter() - started
                val_scores = anomaly_scores(spec.estimator, X["validation"])
                test_scores = anomaly_scores(spec.estimator, X["test"])
                threshold = validation_threshold(val_scores, alert_rate=args.alert_rate)

                for split, scores, y in (
                    ("validation", val_scores, matrices.y["validation"]),
                    ("test", test_scores, matrices.y["test"]),
                ):
                    evaluated = evaluate_ranking(
                        y,
                        scores,
                        alert_rate=args.alert_rate,
                        threshold=threshold,
                    )
                    metric_rows.append(
                        {
                            "window": window,
                            "seed": seed,
                            "split": split,
                            "n_features": len(data.numeric_columns),
                            "n_train_total": int(X["train"].shape[0]),
                            "n_train_fit": int(X_fit.shape[0]),
                            "fit_seconds": fit_seconds,
                            **evaluated,
                        }
                    )
                    frame = raw_features[split].copy()
                    frame.insert(0, "window_id", metadata[split]["window_id"])
                    frame.insert(1, "window_start", metadata[split]["window_start"])
                    frame.insert(2, "window_end", metadata[split]["window_end"])
                    frame["observable_label"] = y
                    frame["incident_overlap"] = metadata[split][
                        "incident_overlap"
                    ].to_numpy()
                    frame["observable_scenarios"] = metadata[split][
                        "observable_scenarios"
                    ].to_numpy()
                    frame["observable_event_count"] = metadata[split][
                        "observable_event_count"
                    ].to_numpy()
                    frame["anomaly_score"] = scores
                    frame["validation_threshold"] = threshold
                    frame["alert_at_validation_threshold"] = scores >= threshold
                    k = max(1, int(np.ceil(len(scores) * args.alert_rate)))
                    order = np.argsort(-scores, kind="stable")
                    selected = np.zeros(len(scores), dtype=bool)
                    selected[order[:k]] = True
                    ranks = np.empty(len(scores), dtype=np.int64)
                    ranks[order] = np.arange(1, len(scores) + 1)
                    frame["rank_descending"] = ranks
                    frame["selected_top_k"] = selected
                    frame["top_k_budget"] = k
                    frame.to_parquet(
                        output_dir
                        / f"http_elliptic_{window}_{split}_seed{seed}.parquet",
                        index=False,
                    )
                    if split == "test":
                        scenario_rows.extend(
                            _scenario_breakdown(frame, window=window, seed=seed)
                        )

                record.update(
                    {
                        "status": "ok",
                        "n_features": len(data.numeric_columns),
                        "n_train_total": int(X["train"].shape[0]),
                        "n_train_fit": int(X_fit.shape[0]),
                        "fit_seconds": fit_seconds,
                        "validation": metric_rows[-2],
                        "test": metric_rows[-1],
                        "parameters": spec.estimator.get_params(deep=False),
                    }
                )
                print(
                    f"[http-ee-diagnostic] {window} seed={seed} "
                    f"test_ap={metric_rows[-1]['average_precision']:.6f}",
                    flush=True,
                )
            except Exception as exc:
                record.update({"status": "failed", "error": repr(exc)})
                print(
                    f"[http-ee-diagnostic] FAILED {window} seed={seed}: {exc}",
                    flush=True,
                )
            run_records.append(record)

    metrics_path = output_dir / "http_elliptic_metrics.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    pd.DataFrame(scenario_rows).to_csv(
        output_dir / "http_elliptic_scenario_breakdown.csv", index=False
    )
    pd.concat(feature_audits, ignore_index=True).to_csv(
        output_dir / "http_feature_audit.csv", index=False
    )
    manifest = {
        "experiment": "CERT r4.2 HTTP-only Elliptic Envelope diagnostic",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "data_directory": str(model_ready),
        "windows": args.windows,
        "seeds": args.seeds,
        "target": "observable_label",
        "feature_set": "http",
        "model": "elliptic_envelope",
        "alert_rate": args.alert_rate,
        "max_train_rows": args.max_train_rows,
        "feature_columns": list(data.numeric_columns) if args.windows else [],
        "methodology": [
            "Preprocessing is fitted on train only.",
            "Elliptic Envelope is fitted without target labels.",
            "The validation-derived scalar threshold is applied unchanged to test.",
            "Exact top-k uses stable score ranking and ceil(n * alert_rate).",
            "Scenario and incident metadata are exported only for post-hoc analysis "
            "and never enter model inputs.",
            "Unlabeled windows are not asserted to be benign.",
            "Mann-Whitney p-values are uncorrected exploratory diagnostics, "
            "not confirmatory inference.",
        ],
        "records": run_records,
    }
    (output_dir / "http_elliptic_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"[http-ee-diagnostic] Metrics: {metrics_path}", flush=True)
    return metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-ready-dir",
        type=Path,
        default=ROOT / "data/processed/cert_r4.2/model_ready_v2_stage2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/cert_r4.2/http_elliptic_diagnostic",
    )
    parser.add_argument(
        "--windows", nargs="+", choices=WINDOW_NAMES, default=["1d", "4h", "1h"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--alert-rate", type=float, default=0.005)
    parser.add_argument("--max-train-rows", type=int, default=5_000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
