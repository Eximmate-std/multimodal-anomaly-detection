from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mad.data.experiment import load_experiment_splits, prepare_matrices


def _write_ready_dataset(root: Path) -> None:
    (root / "features").mkdir(parents=True)
    (root / "splits").mkdir()
    metadata = {
        "numeric_features": [
            "total_events",
            "logon_events",
            "http_events",
        ],
        "categorical_features": ["ldap_role"],
    }
    (root / "features" / "feature_columns.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    for split, role in (
        ("train", "analyst"),
        ("validation", "engineer"),
        ("test", "unseen_role"),
    ):
        pd.DataFrame(
            {
                "total_events": [1.0, 2.0, 3.0],
                "logon_events": [1, 2, 0],
                "http_events": [0, 0, 3],
                "ldap_role": [role, role, None],
                "user_id": ["u1", "u2", "u3"],
                "event_date": pd.to_datetime(
                    ["2010-01-01", "2010-01-02", "2010-01-03"]
                ),
                "incident_label": [0, 1, 0],
                "observable_label": [0, 1, 0],
                "observable_scenarios": [None, "3", None],
                "incident_interval_events": [0, 1, 0],
            }
        ).to_parquet(root / "splits" / f"{split}.parquet", index=False)


def test_loader_uses_whitelist_and_separates_target(tmp_path: Path) -> None:
    _write_ready_dataset(tmp_path)

    data = load_experiment_splits(tmp_path, target="observable_label")

    assert list(data.X["train"].columns) == [
        "total_events",
        "logon_events",
        "http_events",
        "ldap_role",
    ]
    assert data.y["train"].tolist() == [0, 1, 0]
    assert "user_id" not in data.X["train"]
    assert "incident_label" not in data.X["train"]
    assert "observable_scenarios" not in data.X["train"]


def test_modality_feature_set_selects_only_one_modality(tmp_path: Path) -> None:
    _write_ready_dataset(tmp_path)

    data = load_experiment_splits(tmp_path, feature_set="logon")

    assert list(data.X["train"].columns) == ["logon_events"]
    assert data.categorical_columns == ()


def test_preprocessing_is_fitted_on_train_and_handles_unknown_category(
    tmp_path: Path,
) -> None:
    _write_ready_dataset(tmp_path)
    data = load_experiment_splits(tmp_path)
    matrices = prepare_matrices(data, categorical_min_frequency=1)

    assert matrices.X["train"].shape[1] == matrices.X["validation"].shape[1]
    assert matrices.X["train"].shape[1] == matrices.X["test"].shape[1]
    assert matrices.y["test"].tolist() == [0, 1, 0]
    # The test-only category is unknown to the train-fitted encoder and is ignored.
    encoder = matrices.preprocessor.named_transformers_["categorical"].named_steps[
        "onehot"
    ]
    assert "unseen_role" not in encoder.categories_[0]


def test_loader_rejects_target_leakage_in_metadata(tmp_path: Path) -> None:
    _write_ready_dataset(tmp_path)
    metadata_path = tmp_path / "features" / "feature_columns.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["numeric_features"].append("observable_label")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="forbidden features"):
        load_experiment_splits(tmp_path)
