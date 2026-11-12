from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SplitName = Literal["train", "validation", "test"]
TargetName = Literal["observable_label", "incident_label"]
FeatureSet = Literal[
    "multimodal", "multimodal_no_ldap", "shared", "logon", "device", "http",
    "email", "file",
]

SPLIT_NAMES: tuple[SplitName, ...] = ("train", "validation", "test")
TARGET_NAMES: tuple[TargetName, ...] = ("observable_label", "incident_label")
MODALITIES = ("logon", "device", "http", "email", "file")
FORBIDDEN_FEATURES = {
    "user_id",
    "event_date",
    "split",
    "incident_label",
    "observable_label",
    "incident_interval_events",
    "observable_events",
    "observable_scenarios",
    "ldap_snapshot_date",
    "scenario",
    "incident_user",
    "observable_incident_user",
    "observable_detail_file",
    "observable_detail_line",
    "observable_detail_user",
    "event_user_differs_from_incident_user",
    "event_id",
    "source",
    "timestamp",
    "pc",
}


@dataclass(frozen=True)
class ExperimentSplits:
    """Raw, leakage-checked feature tables and labels for one CERT target."""

    X: dict[SplitName, pd.DataFrame]
    y: dict[SplitName, pd.Series]
    target: TargetName
    feature_set: FeatureSet
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    metadata: dict


@dataclass(frozen=True)
class PreparedMatrices:
    """Matrices transformed by a preprocessor fitted on train only."""

    X: dict[SplitName, object]
    y: dict[SplitName, np.ndarray]
    preprocessor: ColumnTransformer
    feature_names: tuple[str, ...]
    target: TargetName
    feature_set: FeatureSet

    @property
    def is_sparse(self) -> bool:
        return sparse.issparse(self.X["train"])


def _read_metadata(root: Path) -> dict:
    path = root / "features" / "feature_columns.json"
    if not path.is_file():
        raise FileNotFoundError(f"Feature metadata not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _select_features(
    metadata: dict,
    feature_set: FeatureSet,
    *,
    include_ldap: bool,
) -> tuple[list[str], list[str]]:
    numeric = list(metadata.get("numeric_features", []))
    categorical = list(metadata.get("categorical_features", []))

    if feature_set == "multimodal":
        selected_numeric = numeric
        selected_categorical = categorical if include_ldap else []
    elif feature_set == "multimodal_no_ldap":
        selected_numeric = numeric
        selected_categorical = []
    elif feature_set == "shared":
        selected_numeric = [
            name for name in numeric
            if not name.startswith(tuple(f"{m}_" for m in MODALITIES))
        ]
        selected_categorical = categorical if include_ldap else []
    elif feature_set in MODALITIES:
        selected_numeric = [
            name for name in numeric if name.startswith(f"{feature_set}_")
        ]
        selected_categorical = []
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    selected = selected_numeric + selected_categorical
    forbidden = sorted(set(selected) & FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(f"Leakage guard rejected forbidden features: {forbidden}")
    if not selected:
        raise ValueError(f"No features selected for feature_set={feature_set!r}")
    return selected_numeric, selected_categorical


def load_experiment_splits(
    model_ready_dir: str | Path,
    *,
    target: TargetName = "observable_label",
    feature_set: FeatureSet = "multimodal",
    include_ldap: bool = True,
) -> ExperimentSplits:
    """Load CERT splits with an explicit feature whitelist and separate target.

    Labels are returned separately and are never included in X. Unlabelled rows
    are retained: a zero label is not interpreted as verified benign activity.
    """
    if target not in TARGET_NAMES:
        raise ValueError(f"target must be one of {TARGET_NAMES}, got {target!r}")

    root = Path(model_ready_dir)
    metadata = _read_metadata(root)
    numeric, categorical = _select_features(
        metadata, feature_set, include_ldap=include_ldap
    )
    selected = numeric + categorical

    X: dict[SplitName, pd.DataFrame] = {}
    y: dict[SplitName, pd.Series] = {}
    for split in SPLIT_NAMES:
        path = root / "splits" / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {split} partition: {path}")
        frame = pd.read_parquet(path)
        required = set(selected) | {target}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{split} partition is missing columns: {missing}")

        unexpected_targets = sorted(set(TARGET_NAMES) & set(selected))
        if unexpected_targets:
            raise ValueError(
                f"Target leakage detected in selected features: {unexpected_targets}"
            )
        X[split] = frame.loc[:, selected].copy()
        y[split] = frame[target].astype("int8").copy()

        if not y[split].isin([0, 1]).all():
            raise ValueError(f"{split} target {target} must be binary 0/1")
        if X[split].columns.duplicated().any():
            raise ValueError(f"Duplicate feature names in {split} partition")

    return ExperimentSplits(
        X=X,
        y=y,
        target=target,
        feature_set=feature_set,
        numeric_columns=tuple(numeric),
        categorical_columns=tuple(categorical),
        metadata=metadata,
    )


def build_preprocessor(
    numeric_columns: tuple[str, ...] | list[str],
    categorical_columns: tuple[str, ...] | list[str],
    *,
    categorical_min_frequency: int = 10,
) -> ColumnTransformer:
    """Build preprocessing; caller must fit it on the training partition only."""
    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, list(numeric_columns)))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=categorical_min_frequency,
                        sparse_output=True,
                    ),
                ),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, list(categorical_columns))
        )

    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )


def prepare_matrices(
    data: ExperimentSplits,
    *,
    categorical_min_frequency: int = 10,
) -> PreparedMatrices:
    """Fit preprocessing on train and transform validation/test without refitting."""
    preprocessor = build_preprocessor(
        data.numeric_columns,
        data.categorical_columns,
        categorical_min_frequency=categorical_min_frequency,
    )
    X_train = preprocessor.fit_transform(data.X["train"])
    X: dict[SplitName, object] = {"train": X_train}
    for split in ("validation", "test"):
        X[split] = preprocessor.transform(data.X[split])

    feature_names = tuple(str(x) for x in preprocessor.get_feature_names_out())
    y = {split: data.y[split].to_numpy(dtype=np.int8) for split in SPLIT_NAMES}
    return PreparedMatrices(
        X=X,
        y=y,
        preprocessor=preprocessor,
        feature_names=feature_names,
        target=data.target,
        feature_set=data.feature_set,
    )


def known_negative_mask(
    data: ExperimentSplits, split: SplitName
) -> np.ndarray:
    """Conservative mask for rows negative under both available CERT labels.

    This is not a guarantee of benign activity: CERT ground truth is incomplete.
    Use only for explicitly documented sensitivity experiments, not as an
    unquestioned ground-truth normal class.
    """
    frame = pd.read_parquet(
        Path(data.metadata.get("_model_ready_dir", ".")) / "splits" / f"{split}.parquet"
    )
    return (
        frame["incident_label"].eq(0).to_numpy()
        & frame["observable_label"].eq(0).to_numpy()
    )
