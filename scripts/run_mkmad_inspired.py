"""Run sparse-anchor MKMAD-inspired fusion experiments on CERT windows."""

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
from mad.models.mkmad import MKMADInspiredDetector, TNorm

ROOT = Path(__file__).resolve().parents[1]
BASE_MODALITIES = ("logon", "device", "http", "email", "file")
WINDOW_NAMES = ("1h", "4h", "1d")


def _dense(matrix: object) -> np.ndarray:
    result = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    result = np.asarray(result, dtype=np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Prepared modality matrix must be finite and two-dimensional")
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


def _load_modality_blocks(
    model_ready: Path, target: str, include_shared: bool, window: str
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    names = list(BASE_MODALITIES)
    if include_shared:
        names.append("shared")
    blocks: dict[str, dict[str, np.ndarray]] = {
        split: {} for split in ("train", "validation", "test")
    }
    labels: dict[str, np.ndarray] = {}
    for name in names:
        data = load_experiment_splits(
            model_ready,
            target=target,
            feature_set=name,
            include_ldap=False,
            window=window,
        )
        matrices = prepare_matrices(data)
        for split in ("train", "validation", "test"):
            blocks[split][name] = _dense(matrices.X[split])
            current_labels = matrices.y[split]
            if split in labels and not np.array_equal(labels[split], current_labels):
                raise ValueError(f"Split row alignment differs for {name}/{split}")
            labels[split] = current_labels
    return blocks, labels


def _run_one(
    *,
    blocks: dict[str, dict[str, np.ndarray]],
    labels: dict[str, np.ndarray],
    t_norm: TNorm,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    detector = MKMADInspiredDetector(
        t_norm=t_norm,
        max_reference_rows=args.max_reference_rows,
        n_anchors=args.anchors,
        n_neighbors=args.neighbors,
        batch_size=args.batch_size,
        random_state=seed,
    )
    started = time.perf_counter()
    detector.fit(blocks["train"])
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    validation_scores = detector.score_samples(blocks["validation"])
    validation_seconds = time.perf_counter() - started
    threshold = validation_threshold(validation_scores, alert_rate=args.alert_rate)
    started = time.perf_counter()
    test_scores = detector.score_samples(blocks["test"])
    test_seconds = time.perf_counter() - started
    return {
        "status": "ok",
        "model": "mkmad_inspired_sparse_anchor",
        "t_norm": t_norm,
        "seed": seed,
        "n_train_total": int(next(iter(blocks["train"].values())).shape[0]),
        "n_reference": detector.n_reference_,
        "n_anchors": min(args.anchors, detector.n_reference_),
        "n_neighbors": min(args.neighbors, detector.n_reference_ - 1),
        "n_modalities": len(detector.modalities_),
        "modalities": list(detector.modalities_),
        "feature_counts": {
            name: int(value.shape[1]) for name, value in blocks["train"].items()
        },
        "fit_seconds": float(fit_seconds),
        "validation_score_seconds": float(validation_seconds),
        "test_score_seconds": float(test_seconds),
        "alert_rate_target": args.alert_rate,
        "threshold_policy": (
            "kth-largest validation score; all ties included with score >= cutoff"
        ),
        "top_k_policy": (
            "exact ceil(n * alert_rate) per partition; stable input-order tie-break"
        ),
        "validation": evaluate_ranking(
            labels["validation"],
            validation_scores,
            alert_rate=args.alert_rate,
            threshold=threshold,
        ),
        "test": evaluate_ranking(
            labels["test"],
            test_scores,
            alert_rate=args.alert_rate,
            threshold=threshold,
        ),
        "parameters": detector.get_params(),
    }


def run(args: argparse.Namespace) -> Path:
    model_ready = Path(args.model_ready_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for window in args.windows:
        for target in args.targets:
            print(f"[mkmad] Loading window={window} target={target}", flush=True)
            blocks, labels = _load_modality_blocks(
                model_ready, target, args.include_shared, window
            )
            for seed in args.seeds:
                for t_norm in args.t_norms:
                    print(
                        f"[mkmad] target={target} t_norm={t_norm} seed={seed}",
                        flush=True,
                    )
                    record: dict[str, Any] = {
                        "window": window,
                        "target": target,
                        "t_norm": t_norm,
                        "seed": seed,
                        "include_shared": args.include_shared,
                    }
                    try:
                        result = _run_one(
                            blocks=blocks,
                            labels=labels,
                            t_norm=t_norm,
                            seed=seed,
                            args=args,
                        )
                        record.update(result)
                        rows.append(
                            {
                                "window": window,
                                "target": target,
                                "t_norm": t_norm,
                                "seed": seed,
                                "include_shared": args.include_shared,
                                "status": "ok",
                                "fit_seconds": result["fit_seconds"],
                                "validation_score_seconds": result[
                                    "validation_score_seconds"
                                ],
                                "test_score_seconds": result["test_score_seconds"],
                                "n_reference": result["n_reference"],
                                "n_anchors": result["n_anchors"],
                                "n_neighbors": result["n_neighbors"],
                                "validation_ap": result["validation"][
                                    "average_precision"
                                ],
                                "validation_roc_auc": result["validation"]["roc_auc"],
                                "validation_top_k_precision": result["validation"][
                                    "top_k_precision"
                                ],
                                "validation_top_k_recall": result["validation"][
                                    "top_k_recall"
                                ],
                                "test_ap": result["test"]["average_precision"],
                                "test_roc_auc": result["test"]["roc_auc"],
                                "test_precision_at_validation_threshold": result[
                                    "test"
                                ].get("threshold_precision"),
                                "test_recall_at_validation_threshold": (
                                    result["test"].get("threshold_recall")
                                ),
                                "test_alert_fraction": result["test"].get(
                                    "alert_fraction"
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
                    except Exception as exc:
                        record.update({"status": "failed", "error": repr(exc)})
                        rows.append(
                            {
                                "window": window,
                                "target": target,
                                "t_norm": t_norm,
                                "seed": seed,
                                "include_shared": args.include_shared,
                                "status": "failed",
                                "error": repr(exc),
                            }
                        )
                        print(f"[mkmad] FAILED {record}", flush=True)
                    records.append(record)

    summary_path = output_dir / "mkmad_inspired_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    manifest_path = model_ready / "manifest.json"
    data_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    manifest = {
        "experiment": "CERT r4.2 MKMAD-inspired sparse-anchor prototype",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "data_directory": str(model_ready),
        "data_manifest": data_manifest,
        "windows": args.windows,
        "targets": args.targets,
        "t_norms": args.t_norms,
        "seeds": args.seeds,
        "include_shared": args.include_shared,
        "alert_rate": args.alert_rate,
        "method_status": (
            "MKMAD-inspired approximation; not a paper-faithful reproduction"
        ),
        "method_notes": [
            "One Gaussian fuzzy similarity relation is fitted per modality using "
            "train reference rows.",
            "For each target modality, the remaining modality relations are "
            "fused by the selected T-norm.",
            "Published KFRAD fuzzy S/T approximation operators are adapted to "
            "modality blocks.",
            "Reference-space lower/upper approximations are sparsified using "
            "anchor k-neighbour graphs.",
            "Exact MKMAD granular outlier factor equations require verification "
            "against the full article.",
        ],
        "training_policy": (
            "Unsupervised: labels are never passed to fit; only train rows "
            "define reference samples, "
            "kernel bandwidths, and fuzzy neighbour graphs."
        ),
        "preprocessing": (
            "Each modality has its own median-imputation and standardization pipeline, "
            "fitted on train only."
        ),
        "records": records,
    }
    (output_dir / "mkmad_inspired_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"[mkmad] Summary: {summary_path}", flush=True)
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
        default=ROOT / "results/cert_r4.2/mkmad_inspired_v2",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("observable_label", "incident_label"),
        default=["observable_label"],
    )
    parser.add_argument(
        "--t-norms",
        nargs="+",
        choices=("minimum", "product", "lukasiewicz"),
        default=["minimum", "product", "lukasiewicz"],
    )
    parser.add_argument("--windows", nargs="+", choices=WINDOW_NAMES, default=["1d"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--include-shared", action="store_true")
    parser.add_argument("--max-reference-rows", type=int, default=1_000)
    parser.add_argument("--anchors", type=int, default=128)
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--alert-rate", type=float, default=0.005)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
