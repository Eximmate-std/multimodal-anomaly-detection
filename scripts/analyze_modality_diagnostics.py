from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from mad.data import load_experiment_splits, prepare_matrices
from mad.evaluation.classification import evaluate_ranking

ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ("logon", "device", "http", "email", "file")
FEATURE_SETS = ("multimodal_no_ldap", "shared", *MODALITIES)
TARGETS = ("observable_label", "incident_label")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _read_inputs(model_ready_dir: Path) -> tuple[pd.DataFrame, dict, dict]:
    feature_path = model_ready_dir / "features" / "user_day.parquet"
    metadata_path = model_ready_dir / "features" / "feature_columns.json"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Missing prepared user-day data: {feature_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing feature metadata: {metadata_path}")
    frame = pd.read_parquet(feature_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    splits = {}
    for split in ("train", "validation", "test"):
        path = model_ready_dir / "splits" / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing split partition: {path}")
        splits[split] = pd.read_parquet(path)
    return frame, metadata, splits


def _present_modalities(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [f"{name}_events" for name in MODALITIES if f"{name}_events" not in frame]
    if missing:
        raise ValueError(f"Missing modality count columns: {missing}")
    return pd.DataFrame(
        {
            name: pd.to_numeric(frame[f"{name}_events"], errors="coerce").fillna(0)
            .gt(0)
            .to_numpy()
            for name in MODALITIES
        },
        index=frame.index,
    )


def _scenario_values(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def analyze_label_composition(
    frame: pd.DataFrame, target: str
) -> dict[str, pd.DataFrame]:
    if target not in frame:
        raise ValueError(f"Target column is absent: {target}")
    labels = pd.to_numeric(frame[target], errors="coerce").fillna(0).astype(bool)
    positive = frame.loc[labels].copy()
    negative = frame.loc[~labels].copy()
    presence = _present_modalities(frame)
    positive_presence = presence.loc[labels]
    negative_presence = presence.loc[~labels]

    rows = []
    for modality in MODALITIES:
        pos_present = int(positive_presence[modality].sum())
        neg_present = int(negative_presence[modality].sum())
        pos_absent = len(positive) - pos_present
        neg_absent = len(negative) - neg_present
        try:
            odds_ratio = float(
                (pos_present * neg_absent) / (pos_absent * neg_present)
            )
        except ZeroDivisionError:
            odds_ratio = float("inf") if pos_present * neg_absent else float("nan")
        rows.append(
            {
                "target": target,
                "modality": modality,
                "positive_user_days": len(positive),
                "positive_days_with_modality": pos_present,
                "positive_modality_rate": pos_present / len(positive)
                if len(positive)
                else np.nan,
                "unlabelled_days": len(negative),
                "unlabelled_days_with_modality": neg_present,
                "unlabelled_modality_rate": neg_present / len(negative)
                if len(negative)
                else np.nan,
                "presence_rate_ratio": (
                    (pos_present / len(positive)) / (neg_present / len(negative))
                    if len(positive) and len(negative) and neg_present
                    else np.nan
                ),
                "presence_odds_ratio": odds_ratio,
                "positive_source_event_count": int(
                    pd.to_numeric(positive[f"{modality}_events"], errors="coerce")
                    .fillna(0)
                    .sum()
                ),
            }
        )
    modality_summary = pd.DataFrame(rows)

    pattern_rows = []
    if len(positive):
        patterns = positive_presence.apply(
            lambda row: "+".join(name for name in MODALITIES if row[name]) or "none",
            axis=1,
        )
        counts = patterns.value_counts()
        for pattern, count in counts.items():
            pattern_rows.append(
                {
                    "target": target,
                    "modality_pattern": pattern,
                    "positive_user_days": int(count),
                    "share_of_positive_user_days": float(count / len(positive)),
                }
            )
    overlap_summary = pd.DataFrame(pattern_rows)

    scenario_rows = []
    if target == "observable_label" and "observable_scenarios" in positive:
        scenario_frame = positive[["observable_scenarios"]].copy()
        scenario_frame["present"] = list(positive_presence.to_numpy())
        exploded = []
        for _, row in scenario_frame.iterrows():
            for scenario in _scenario_values(row["observable_scenarios"]):
                exploded.append((scenario, row["present"]))
        scenario_ids = sorted({item[0] for item in exploded})
        for scenario in scenario_ids:
            selected = [flags for current, flags in exploded if current == scenario]
            for modality_index, modality in enumerate(MODALITIES):
                count = sum(bool(flags[modality_index]) for flags in selected)
                scenario_rows.append(
                    {
                        "target": target,
                        "scenario": scenario,
                        "positive_user_days": len(selected),
                        "modality": modality,
                        "days_with_modality": int(count),
                        "modality_rate": count / len(selected) if selected else np.nan,
                    }
                )
    scenario_summary = pd.DataFrame(
        scenario_rows,
        columns=[
            "target",
            "scenario",
            "positive_user_days",
            "modality",
            "days_with_modality",
            "modality_rate",
        ],
    )
    return {
        "modality_presence": modality_summary,
        "positive_overlap_patterns": overlap_summary,
        "scenario_modality_presence": scenario_summary,
    }


def _distribution_row(
    target: str, feature: str, positive: np.ndarray, unlabelled: np.ndarray
) -> dict[str, Any]:
    positive = positive[np.isfinite(positive)]
    unlabelled = unlabelled[np.isfinite(unlabelled)]
    if not len(positive) or not len(unlabelled):
        return {"target": target, "feature": feature, "n_positive": len(positive)}
    q = np.quantile(unlabelled, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    positive_q = np.quantile(positive, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    u_stat = float(
        mannwhitneyu(positive, unlabelled, alternative="two-sided").statistic
    )
    rank_biserial = 2.0 * u_stat / (len(positive) * len(unlabelled)) - 1.0
    unlabelled_iqr = float(q[2] - q[0])
    return {
        "target": target,
        "feature": feature,
        "n_positive": len(positive),
        "n_unlabelled": len(unlabelled),
        "positive_zero_rate": float(np.mean(positive == 0)),
        "unlabelled_zero_rate": float(np.mean(unlabelled == 0)),
        "positive_mean": float(np.mean(positive)),
        "unlabelled_mean": float(np.mean(unlabelled)),
        "positive_std": float(np.std(positive)),
        "unlabelled_std": float(np.std(unlabelled)),
        "positive_q25": float(positive_q[0]),
        "positive_median": float(positive_q[1]),
        "positive_q75": float(positive_q[2]),
        "positive_q90": float(positive_q[3]),
        "positive_q95": float(positive_q[4]),
        "positive_q99": float(positive_q[5]),
        "unlabelled_q25": float(q[0]),
        "unlabelled_median": float(q[1]),
        "unlabelled_q75": float(q[2]),
        "unlabelled_q90": float(q[3]),
        "unlabelled_q95": float(q[4]),
        "unlabelled_q99": float(q[5]),
        "median_difference_over_unlabelled_iqr": (
            float((np.median(positive) - q[1]) / unlabelled_iqr)
            if unlabelled_iqr > 0
            else np.nan
        ),
        "rank_biserial_correlation": rank_biserial,
    }


def analyze_feature_distributions(
    frame: pd.DataFrame, numeric_features: list[str]
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        if target not in frame:
            continue
        labels = pd.to_numeric(frame[target], errors="coerce").fillna(0).to_numpy()
        for feature in numeric_features:
            if feature not in frame:
                continue
            values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(
                dtype=float
            )
            rows.append(
                _distribution_row(
                    target, feature, values[labels == 1], values[labels == 0]
                )
            )
    return pd.DataFrame(rows)


def _empirical_cdf_scores(
    train_values: np.ndarray, evaluation_values: np.ndarray
) -> dict[str, np.ndarray]:
    reference = np.sort(train_values[np.isfinite(train_values)])
    if not len(reference):
        raise ValueError("Cannot estimate empirical CDF from empty training data")
    values = np.asarray(evaluation_values, dtype=float)
    left = np.searchsorted(reference, values, side="left")
    right = np.searchsorted(reference, values, side="right")
    cdf = (left + right) / (2.0 * len(reference))
    cdf[~np.isfinite(values)] = 0.5
    return {
        "high_tail": cdf,
        "low_tail": 1.0 - cdf,
        "two_sided_tail": np.abs(2.0 * cdf - 1.0),
    }


def _ranking_row(
    feature: str,
    direction: str,
    y_validation: np.ndarray,
    validation_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    alert_rate: float,
) -> dict[str, Any]:
    validation = evaluate_ranking(
        y_validation, validation_scores, alert_rate=alert_rate
    )
    test = evaluate_ranking(y_test, test_scores, alert_rate=alert_rate)
    return {
        "feature": feature,
        "score_direction": direction,
        "validation_ap": validation["average_precision"],
        "validation_roc_auc": validation["roc_auc"],
        "validation_top_k_precision": validation["top_k_precision"],
        "validation_top_k_recall": validation["top_k_recall"],
        "test_ap": test["average_precision"],
        "test_roc_auc": test["roc_auc"],
        "test_top_k_precision": test["top_k_precision"],
        "test_top_k_recall": test["top_k_recall"],
        "test_top_k": test["top_k"],
    }


def analyze_univariate_signal(
    splits: dict[str, pd.DataFrame],
    numeric_features: list[str],
    alert_rate: float,
) -> pd.DataFrame:
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]
    y_validation = validation["observable_label"].to_numpy(dtype=np.int8)
    y_test = test["observable_label"].to_numpy(dtype=np.int8)
    rows = []

    candidates = list(numeric_features)
    for modality in MODALITIES:
        candidates.append(f"{modality}_present")
    for feature in candidates:
        if feature.endswith("_present"):
            modality = feature.removesuffix("_present")
            train_values = train[f"{modality}_events"].to_numpy(dtype=float) > 0
            validation_values = (
                validation[f"{modality}_events"].to_numpy(dtype=float) > 0
            )
            test_values = test[f"{modality}_events"].to_numpy(dtype=float) > 0
            score_variants = {
                "presence": (
                    validation_values.astype(float),
                    test_values.astype(float),
                ),
                "absence": (
                    (~validation_values).astype(float),
                    (~test_values).astype(float),
                ),
            }
        else:
            train_values = pd.to_numeric(train[feature], errors="coerce").to_numpy(
                dtype=float
            )
            validation_values = pd.to_numeric(
                validation[feature], errors="coerce"
            ).to_numpy(dtype=float)
            test_values = pd.to_numeric(test[feature], errors="coerce").to_numpy(
                dtype=float
            )
            finite_train = train_values[np.isfinite(train_values)]
            if len(np.unique(finite_train)) < 2:
                continue
            validation_scores = _empirical_cdf_scores(
                train_values, validation_values
            )
            test_scores = _empirical_cdf_scores(train_values, test_values)
            score_variants = {
                name: (validation_scores[name], test_scores[name])
                for name in validation_scores
            }
        for direction, (validation_score, test_score) in score_variants.items():
            rows.append(
                _ranking_row(
                    feature,
                    direction,
                    y_validation,
                    np.asarray(validation_score, dtype=float),
                    y_test,
                    np.asarray(test_score, dtype=float),
                    alert_rate,
                )
            )
    return pd.DataFrame(rows)


def _feature_block(feature_name: str) -> str:
    name = feature_name.removeprefix("numeric__")
    name = name.removeprefix("missingindicator_")
    for modality in MODALITIES:
        if name.startswith(f"{modality}_"):
            return modality
    return "shared"


def _correlation_summary(
    matrix: np.ndarray, feature_names: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    matrix = np.asarray(matrix, dtype=float)
    variances = np.var(matrix, axis=0)
    valid = np.isfinite(variances) & (variances > 1e-12)
    matrix = matrix[:, valid]
    names = [name for name, keep in zip(feature_names, valid, strict=True) if keep]
    if matrix.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame(), {
            "effective_rank": float(matrix.shape[1]),
            "n_nonconstant_features": int(matrix.shape[1]),
        }
    correlation = np.corrcoef(matrix, rowvar=False)
    blocks = [_feature_block(name) for name in names]
    high_pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = float(correlation[i, j])
            if abs(value) >= 0.8:
                high_pairs.append(
                    {
                        "feature_a": names[i],
                        "feature_b": names[j],
                        "correlation": value,
                        "block_a": blocks[i],
                        "block_b": blocks[j],
                    }
                )
    block_pairs = []
    unique_blocks = sorted(set(blocks))
    for i, block_a in enumerate(unique_blocks):
        idx_a = [j for j, block in enumerate(blocks) if block == block_a]
        for block_b in unique_blocks[i:]:
            idx_b = [j for j, block in enumerate(blocks) if block == block_b]
            values = [
                abs(float(correlation[a, b]))
                for a in idx_a
                for b in idx_b
                if a != b or block_a != block_b
            ]
            if values:
                block_pairs.append(
                    {
                        "block_a": block_a,
                        "block_b": block_b,
                        "mean_absolute_correlation": float(np.mean(values)),
                        "max_absolute_correlation": float(np.max(values)),
                        "n_feature_pairs": len(values),
                    }
                )
    eigenvalues = np.linalg.eigvalsh(correlation)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = float(eigenvalues.sum())
    probabilities = eigenvalues / total if total else eigenvalues
    positive_probabilities = probabilities[probabilities > 0]
    effective_rank = float(
        np.exp(-np.sum(positive_probabilities * np.log(positive_probabilities)))
    )
    diagnostics = {
        "n_nonconstant_features": int(matrix.shape[1]),
        "effective_rank": effective_rank,
        "effective_rank_fraction": effective_rank / matrix.shape[1],
        "largest_eigenvalue": float(eigenvalues[-1]),
        "smallest_positive_eigenvalue": float(
            eigenvalues[eigenvalues > 1e-10].min()
        )
        if np.any(eigenvalues > 1e-10)
        else 0.0,
    }
    return pd.DataFrame(high_pairs), pd.DataFrame(block_pairs), diagnostics


def analyze_early_fusion_geometry(
    model_ready_dir: Path, seed: int, pair_sample_size: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    block_rows = []
    feature_corr_frames = []
    block_corr_frames = []
    geometry = {}
    rng = np.random.default_rng(seed)

    for feature_set in FEATURE_SETS:
        data = load_experiment_splits(
            model_ready_dir,
            target="observable_label",
            feature_set=feature_set,
            include_ldap=False,
        )
        prepared = prepare_matrices(data)
        train_matrix = prepared.X["train"]
        if hasattr(train_matrix, "toarray"):
            train_matrix = train_matrix.toarray()
        train_matrix = np.asarray(train_matrix, dtype=np.float64)
        feature_names = prepared.feature_names
        n_rows, n_features = train_matrix.shape
        geometry[feature_set] = {
            "n_train_rows": int(n_rows),
            "n_features": int(n_features),
        }

        if feature_set != "multimodal_no_ldap":
            continue

        n_pairs = min(pair_sample_size, n_rows)
        left = rng.integers(0, n_rows, size=n_pairs)
        right = rng.integers(0, n_rows, size=n_pairs)
        same = left == right
        while np.any(same):
            right[same] = rng.integers(0, n_rows, size=int(same.sum()))
            same = left == right
        squared_differences = (train_matrix[left] - train_matrix[right]) ** 2
        block_indices: dict[str, list[int]] = {}
        for index, name in enumerate(feature_names):
            block_indices.setdefault(_feature_block(name), []).append(index)
        total_distance = squared_differences.sum(axis=1)
        mean_total_distance = float(np.mean(total_distance))
        for block, indices in sorted(block_indices.items()):
            contribution = squared_differences[:, indices].sum(axis=1)
            block_rows.append(
                {
                    "feature_set": feature_set,
                    "block": block,
                    "n_features": len(indices),
                    "feature_share": len(indices) / n_features,
                    "mean_squared_distance_contribution": float(
                        np.mean(contribution)
                    ),
                    "mean_distance_share": float(
                        np.mean(contribution / np.maximum(total_distance, 1e-12))
                    ),
                    "share_of_total_mean_squared_distance": (
                        float(np.mean(contribution)) / mean_total_distance
                        if mean_total_distance
                        else np.nan
                    ),
                }
            )
        high_pairs, block_pairs, diagnostics = _correlation_summary(
            train_matrix, feature_names
        )
        feature_corr_frames.append(high_pairs)
        block_corr_frames.append(block_pairs)
        geometry[feature_set].update(diagnostics)
        geometry[feature_set]["distance_pairs_sampled"] = int(n_pairs)

    return (
        pd.DataFrame(block_rows),
        pd.concat(feature_corr_frames, ignore_index=True)
        if feature_corr_frames
        else pd.DataFrame(),
        pd.concat(block_corr_frames, ignore_index=True)
        if block_corr_frames
        else pd.DataFrame(),
        geometry,
    )


def run(args: argparse.Namespace) -> Path:
    model_ready_dir = Path(args.model_ready_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, metadata, splits = _read_inputs(model_ready_dir)
    numeric_features = list(metadata.get("numeric_features", []))

    report: dict[str, Any] = {
        "dataset": metadata.get("dataset", "unknown"),
        "analysis_unit": metadata.get("analysis_unit", "unknown"),
        "model_ready_dir": str(model_ready_dir),
        "n_user_days": int(len(frame)),
        "numeric_feature_count": len(numeric_features),
        "targets": {},
        "early_fusion_geometry": {},
        "interpretation_warnings": [
            "A zero observable_label means no matched detailed observable event was found; "
            "it does not prove benign activity.",
            "incident_label is a coarse user-day overlap label, not an event-level "
            "maliciousness assertion.",
            "The descriptive summaries use all prepared rows and are not fitted "
            "predictive models.",
            "Univariate empirical-CDF scores are diagnostic screens, not substitutes "
            "for retrained multivariate detector ablations.",
            "Early-fusion geometry is estimated from train only; validation and test "
            "are not used to fit transformations or geometry summaries.",
        ],
    }

    for target in TARGETS:
        composition = analyze_label_composition(frame, target)
        for name, table in composition.items():
            _write_csv(table, output_dir / f"{target}_{name}.csv")
        report["targets"][target] = {
            "positive_user_days": int(frame[target].sum()),
            "unlabelled_user_days": int((1 - frame[target]).sum()),
        }

    distributions = analyze_feature_distributions(frame, numeric_features)
    _write_csv(distributions, output_dir / "feature_distributions.csv")

    univariate = analyze_univariate_signal(splits, numeric_features, args.alert_rate)
    _write_csv(univariate, output_dir / "univariate_signal_screen.csv")

    block_distance, high_correlations, block_correlations, geometry = (
        analyze_early_fusion_geometry(
            model_ready_dir, args.seed, args.distance_pairs
        )
    )
    _write_csv(block_distance, output_dir / "early_fusion_distance_contributions.csv")
    _write_csv(high_correlations, output_dir / "early_fusion_high_correlations.csv")
    _write_csv(block_correlations, output_dir / "early_fusion_block_correlations.csv")
    report["early_fusion_geometry"] = geometry

    (output_dir / "modality_diagnostics_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"[modality-diagnostics] Output: {output_dir}", flush=True)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose modality composition, features, and early-fusion geometry."
        )
    )
    parser.add_argument(
        "--model-ready-dir",
        type=Path,
        default=ROOT / "data/processed/cert_r4.2/model_ready",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/cert_r4.2/modality_diagnostics",
    )
    parser.add_argument("--alert-rate", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distance-pairs", type=int, default=20_000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
