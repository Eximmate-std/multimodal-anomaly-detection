"""Aggregate disjoint walk-forward test blocks after feature selection."""

import argparse
from pathlib import Path

import pandas as pd


def select_config(data):
    keys = ["start", "end", "method"]
    order = data.sort_values(
        ["validation_incidents_alerted", "validation_ap"],
        ascending=False,
        kind="stable",
        na_position="last",
    )
    choices = order.drop_duplicates(keys)[keys + ["representation"]]
    result = data.drop(columns=["selected_by_validation"]).merge(
        choices.assign(selected_by_validation=True),
        on=keys + ["representation"],
        how="left",
        validate="many_to_one",
    )
    result["selected_by_validation"] = result.selected_by_validation.eq(True)
    return result, choices


def summary(data):
    groups = []
    for selection in ("selected_by_validation", "all_configurations"):
        chosen = (
            data.loc[data.selected_by_validation]
            if selection == "selected_by_validation"
            else data
        )
        group_names = ["method", "policy", "rate"]
        if selection == "all_configurations":
            group_names.append("representation")
        aggregate = chosen.groupby(group_names, as_index=False).agg(
            folds=("start", "nunique"),
            incidents=("incident_count", "sum"),
            incidents_alerted=("incidents_alerted", "sum"),
            marked_windows=("n_positive", "sum"),
            marked_windows_alerted=("marked_windows_alerted", "sum"),
            issued=("issued", "sum"),
            alerts_on_unmarked_windows=("threshold_on_unlabelled", "sum"),
            mean_fold_ap=("average_precision", "mean"),
            mean_fold_roc_auc=("roc_auc", "mean"),
            mean_fold_pt=("pt", "mean"),
        )
        aggregate.insert(0, "selection", selection)
        aggregate["incident_recall"] = aggregate.incidents_alerted / aggregate.incidents
        groups.append(aggregate)
    return pd.concat(groups, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", required=True, type=Path, nargs="+")
    parser.add_argument("--choices", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data, choices = select_config(pd.concat([pd.read_csv(p) for p in args.folds]))
    if args.choices is not None:
        with args.choices.open("x", encoding="utf-8", newline="") as stream:
            choices.to_csv(stream, index=False)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        summary(data).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
