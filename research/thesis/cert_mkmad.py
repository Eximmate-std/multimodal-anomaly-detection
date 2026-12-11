"""Run dense MKMAD on a label-independent, retrospective CERT subset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from mkmad_dense import mkmad, rbf
from thesis_pilot import ranking

from mad.data import load_experiment_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    blocks = []
    targets = None
    for name in ("http", "device", "file", "email", "logon"):
        data = load_experiment_splits(args.cert, feature_set=name, window="1d")
        blocks.append(data.X["test"][[f"{name}_events"]].to_numpy(float))
        targets = data.y["test"].to_numpy()
    idx = np.sort(
        np.random.default_rng(args.seed).choice(len(targets), 1024, replace=False)
    )
    score = mkmad([rbf(block[idx], 0.5) for block in blocks])
    row = dict(
        model="mkmad_dense",
        protocol="transductive_test_subset",
        seed=args.seed,
        sigma=0.5,
        **ranking(targets[idx], score),
    )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame([row]).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
