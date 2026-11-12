"""Run reproducible classical unsupervised baselines on prepared CERT windows."""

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
import sklearn

from mad.data import load_experiment_splits, prepare_matrices
from mad.evaluation.classification import evaluate_ranking, validation_threshold
from mad.models.classical import (
    ModelName,
    anomaly_scores,
    deterministic_subsample,
    make_detector,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES: tuple[ModelName, ...] = (
    "isolation_forest",
    "lof",
    "one_class_svm",
    "elliptic_envelope",
)
WINDOW_NAMES = ("1h", "4h", "1d")
DEFAULT_FEATURE_SETS = (
    "multimodal_no_ldap",
    "shared",
    "logon",
    "device",
    "http",
    "email",
    "file",
)


def _dense(matrix: object) -> np.ndarray:
    """Convert the numeric-only design matrix to a finite dense float array."""
    if hasattr(matrix, "toarray"):
        result = matrix.toarray()
    else:
        result = np.asarray(matrix)
    result = np.asarray(result, dtype=np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Preprocessed feature matrix must be finite and 2D")
    return result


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


def _run_one(
    *,
    model_name: ModelName,
    X_train: np.ndarray,
    X_validation: np.ndarray,
    X_test: np.ndarray,
    y_validation: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    alert_rate: float,
    lof_max_train_rows: int,
    svm_max_train_rows: int,
    elliptic_max_train_rows: int,
) -> dict[str, Any]:
    spec = make_detector(
        model_name,
        random_state=seed,
        lof_max_train_rows=lof_max_train_rows,
        svm_max_train_rows=svm_max_train_rows,
        elliptic_max_train_rows=elliptic_max_train_rows,
    )
    X_fit = deterministic_subsample(
        X_train, max_rows=spec.max_train_rows, random_state=seed
    )
    started = time.perf_counter()
    spec.estimator.fit(X_fit)
    fit_seconds = time.perf_counter() - started

    validation_scores = anomaly_scores(spec.estimator, X_validation)
    threshold = validation_threshold(validation_scores, alert_rate=alert_rate)
    test_scores = anomaly_scores(spec.estimator, X_test)
    return {
        "status": "ok",
        "model": model_name,
        "seed": seed,
        "n_train_total": int(X_train.shape[0]),
        "n_train_fit": int(X_fit.shape[0]),
        "n_features": int(X_train.shape[1]),
        "fit_seconds": float(fit_seconds),
        "alert_rate_target": alert_rate,
        "threshold_policy": (
            "kth-largest validation score; all ties included with score >= cutoff"
        ),
        "top_k_policy": (
            "exact ceil(n * alert_rate) per partition; stable input-order tie-break"
        ),
        "validation": evaluate_ranking(
            y_validation, validation_scores, alert_rate=alert_rate, threshold=threshold
        ),
        "test": evaluate_ranking(
            y_test, test_scores, alert_rate=alert_rate, threshold=threshold
        ),
        "parameters": spec.estimator.get_params(deep=False),
    }


def run(args: argparse.Namespace) -> Path:
    model_ready = Path(args.model_ready_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []

    for window in args.windows:
        for target in args.targets:
            for feature_set in args.feature_sets:
                print(
                    f"[baselines] window={window} target={target} "
                    f"feature_set={feature_set}",
                    flush=True,
                )
                data = load_experiment_splits(
                    model_ready,
                    target=target,
                    feature_set=feature_set,
                    include_ldap=False,
                    window=window,
                )
                matrices = prepare_matrices(data)
                X = {
                    split: _dense(matrices.X[split])
                    for split in ("train", "validation", "test")
                }
                y_validation = matrices.y["validation"]
                y_test = matrices.y["test"]

                for seed in args.seeds:
                    for model_name in args.models:
                        record: dict[str, Any] = {
                            "window": window,
                            "target": target,
                            "feature_set": feature_set,
                            "model": model_name,
                            "seed": seed,
                        }
                        try:
                            result = _run_one(
                                model_name=model_name,
                                X_train=X["train"],
                                X_validation=X["validation"],
                                X_test=X["test"],
                                y_validation=y_validation,
                                y_test=y_test,
                                seed=seed,
                                alert_rate=args.alert_rate,
                                lof_max_train_rows=args.lof_max_train_rows,
                                svm_max_train_rows=args.svm_max_train_rows,
                                elliptic_max_train_rows=args.elliptic_max_train_rows,
                            )
                            record.update(result)
                            rows.append(
                                {
                                    "window": window,
                                    "target": target,
                                    "feature_set": feature_set,
                                    "model": model_name,
                                    "seed": seed,
                                    "status": "ok",
                                    "fit_seconds": result["fit_seconds"],
                                    "n_train_fit": result["n_train_fit"],
                                    "n_features": result["n_features"],
                                    "validation_ap": result["validation"][
                                        "average_precision"
                                    ],
                                    "validation_alert_fraction": (
                                        result["validation"].get(
                                            "alert_fraction", float("nan")
                                        )
                                    ),
                                    "validation_top_k_precision": result["validation"][
                                        "top_k_precision"
                                    ],
                                    "validation_top_k_recall": result["validation"][
                                        "top_k_recall"
                                    ],
                                    "test_ap": result["test"]["average_precision"],
                                    "test_roc_auc": result["test"]["roc_auc"],
                                    "test_precision_at_validation_threshold": (
                                        result["test"].get(
                                            "threshold_precision", float("nan")
                                        )
                                    ),
                                    "test_recall_at_validation_threshold": (
                                        result["test"].get(
                                            "threshold_recall", float("nan")
                                        )
                                    ),
                                    "test_alert_fraction": result["test"].get(
                                        "alert_fraction", float("nan")
                                    ),
                                    "test_top_k_precision": result["test"][
                                        "top_k_precision"
                                    ],
                                    "test_top_k_recall": result["test"]["top_k_recall"],
                                    "test_top_k": result["test"]["top_k"],
                                    "test_n_positive": result["test"]["n_positive"],
                                    "test_prevalence": result["test"]["prevalence"],
                                }
                            )
                        except Exception as exc:  # Keep failed runs.
                            record.update({"status": "failed", "error": repr(exc)})
                            rows.append(
                                {
                                    "window": window,
                                    "target": target,
                                    "feature_set": feature_set,
                                    "model": model_name,
                                    "seed": seed,
                                    "status": "failed",
                                    "error": repr(exc),
                                }
                            )
                            print(f"[baselines] FAILED {record}", flush=True)
                        run_records.append(record)

    timestamp = datetime.now(UTC).isoformat()
    summary_path = output_dir / "classical_baselines_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    manifest_path = model_ready / "manifest.json"
    data_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    run_manifest = {
        "experiment": "CERT r4.2 classical unsupervised baselines",
        "created_at_utc": timestamp,
        "git_revision": _git_revision(),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "data_directory": str(model_ready),
        "data_manifest": data_manifest,
        "windows": args.windows,
        "targets": args.targets,
        "feature_sets": args.feature_sets,
        "models": args.models,
        "seeds": args.seeds,
        "alert_rate": args.alert_rate,
        "alert_budget_interpretation": {
            "validation_threshold": (
                "A scalar kth-largest validation score is applied unchanged "
                "with >=; tied scores can make the realized alert fraction exceed "
                "the nominal target."
            ),
            "top_k": (
                "An exact ceil(n * alert_rate) capacity is applied independently "
                "to each partition; ties are resolved by stable input row order."
            ),
        },
        "include_ldap": False,
        "training_policy": (
            "Unsupervised: y_train is never passed to fit. The train pool may "
            "contain unlabelled anomalies and known positives; this is an "
            "explicit contaminated-unsupervised setting."
        ),
        "preprocessing": (
            "Numeric-only features; median imputation and standardization are "
            "fit on train and applied unchanged to validation/test."
        ),
        "records": run_records,
    }
    (output_dir / "classical_baselines_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"[baselines] Summary: {summary_path}", flush=True)
    return summary_path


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
        default=ROOT / "results/cert_r4.2/classical_baselines_v2",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("observable_label", "incident_label"),
        default=["observable_label"],
    )
    parser.add_argument("--feature-sets", nargs="+", default=list(DEFAULT_FEATURE_SETS))
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES)
    )
    parser.add_argument("--windows", nargs="+", choices=WINDOW_NAMES, default=["1d"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--alert-rate", type=float, default=0.005)
    parser.add_argument("--lof-max-train-rows", type=int, default=5_000)
    parser.add_argument("--svm-max-train-rows", type=int, default=5_000)
    parser.add_argument("--elliptic-max-train-rows", type=int, default=5_000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
