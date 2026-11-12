from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mad.data import load_experiment_splits, prepare_matrices


WINDOWS = ("1h", "4h", "1d")


def _write_stage2_dataset(root: Path) -> None:
    (root / "features").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "splits").mkdir()
    metadata = {
        "version": "model_ready_v2_stage2",
        "feature_columns_by_window": {
            window: [
                "total_events",
                "logon_events",
                "history_logon_events_mean_30",
                "device_events",
                "history_device_events_mean_30",
                "http_unique_hosts",
                "email_unique_recipients",
                "file_unique_names",
                "cross_modal_transitions",
                "history_total_events_mean_30",
            ]
            for window in WINDOWS
        },
        "forbidden_as_model_inputs": [
            "window_id",
            "user_id",
            "window_start",
            "window_end",
            "split",
            "observable_label",
            "incident_overlap",
        ],
    }
    (root / "features" / "feature_columns.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    for window in WINDOWS:
        labels = pd.DataFrame(
            {
                "window_id": [f"{window}-a", f"{window}-b", f"{window}-c"],
                "observable_label": [0, 1, 0],
                "incident_overlap": [0, 1, 1],
            }
        )
        labels.to_parquet(
            root / "labels" / f"window_labels_{window}.parquet", index=False
        )
        for split, suffix in (("train", "a"), ("validation", "b"), ("test", "c")):
            pd.DataFrame(
                {
                    "window_id": [f"{window}-{suffix}"],
                    "user_id": ["u1"],
                    "window_start": pd.to_datetime(["2010-01-01"]),
                    "window_end": pd.to_datetime(["2010-01-01 01:00"]),
                    "split": [split],
                    "total_events": [5.0],
                    "logon_events": [1.0],
                    "history_logon_events_mean_30": [0.5],
                    "device_events": [2.0],
                    "history_device_events_mean_30": [1.0],
                    "http_unique_hosts": [1.0],
                    "email_unique_recipients": [1.0],
                    "file_unique_names": [0.0],
                    "cross_modal_transitions": [2.0],
                    "history_total_events_mean_30": [4.0],
                }
            ).to_parquet(root / "splits" / f"{window}_{split}.parquet", index=False)


@pytest.mark.parametrize("window", WINDOWS)
def test_stage2_loader_joins_labels_and_excludes_metadata(
    tmp_path: Path, window: str
) -> None:
    _write_stage2_dataset(tmp_path)
    data = load_experiment_splits(
        tmp_path,
        target="observable_label",
        feature_set="multimodal_no_ldap",
        include_ldap=False,
        window=window,
    )
    assert data.window_name == window
    assert data.X["train"].shape == (1, 10)
    assert data.y["validation"].tolist() == [1]
    assert "window_id" not in data.X["train"]
    assert "user_id" not in data.X["train"]
    assert "observable_label" not in data.X["train"]
    assert data.categorical_columns == ()
    matrices = prepare_matrices(data)
    assert matrices.X["train"].shape[1] == matrices.X["validation"].shape[1]


def test_stage2_incident_label_alias_maps_to_incident_overlap(tmp_path: Path) -> None:
    _write_stage2_dataset(tmp_path)
    data = load_experiment_splits(
        tmp_path, target="incident_label", feature_set="shared", window="1d"
    )
    assert data.y["test"].tolist() == [1]


def test_stage2_modality_sets_include_modality_history(tmp_path: Path) -> None:
    _write_stage2_dataset(tmp_path)
    logon = load_experiment_splits(tmp_path, feature_set="logon", window="1d")
    device = load_experiment_splits(tmp_path, feature_set="device", window="1d")
    shared = load_experiment_splits(tmp_path, feature_set="shared", window="1d")
    assert list(logon.X["train"].columns) == [
        "logon_events",
        "history_logon_events_mean_30",
    ]
    assert list(device.X["train"].columns) == [
        "device_events",
        "history_device_events_mean_30",
    ]
    assert "cross_modal_transitions" in shared.X["train"]
    assert "history_total_events_mean_30" in shared.X["train"]
    assert "logon_events" not in shared.X["train"]


def test_stage2_requires_explicit_window(tmp_path: Path) -> None:
    _write_stage2_dataset(tmp_path)
    with pytest.raises(ValueError, match="require window"):
        load_experiment_splits(tmp_path)


def test_stage2_rejects_unmatched_feature_windows(tmp_path: Path) -> None:
    _write_stage2_dataset(tmp_path)
    path = tmp_path / "labels" / "window_labels_1d.parquet"
    pd.read_parquet(path).iloc[:2].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="no matching label"):
        load_experiment_splits(tmp_path, window="1d")
