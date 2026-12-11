"""Check three more shared variants against primary MAT files, then benchmark."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from thesis_pilot import ranking

from mad.models.mkmad import MKMADInspiredDetector

NAMES = (
    "diabetes_tested_positive_26_variant1",
    "heart270_2_16_variant1",
    "lymphography",
)
EXPECTED = ((526, 8), (166, 13), (148, 18))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--mat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for stem, expected in zip(NAMES, EXPECTED, strict=True):
        npz_path = args.npz / f"{stem}.npz"
        mat_path = args.mat / f"{stem}.mat"
        with np.load(npz_path, allow_pickle=False) as data:
            x, y = data["X"], data["y"]
            nominal = data["nominals"].astype(bool)
        mat = loadmat(mat_path)["trandata"]
        error = float(np.max(np.abs(mat[:, :-1] - x)))
        if x.shape != expected or not np.array_equal(mat[:, -1], y) or error > 3e-7:
            raise ValueError(f"{stem}: data arrays differ from primary source")
        if nominal.any() and (~nominal).any():
            mask = nominal
            grouping = "nominal_numeric"
        else:
            mask = np.arange(x.shape[1]) < x.shape[1] // 2
            grouping = "positional_split"
        span = np.ptp(x, axis=0)
        scaled = (x - x.min(axis=0)) / np.where(span, span, 1)
        scaled[:, nominal] = x[:, nominal]
        blocks = {"first": scaled[:, mask], "second": scaled[:, ~mask]}
        estimator = MKMADInspiredDetector(random_state=42).fit(blocks)
        rows.append(
            dict(
                dataset=stem,
                feature_count=x.shape[1],
                nominal_count=int(nominal.sum()),
                grouping=grouping,
                max_mat_npz_error=error,
                npz_sha256=hashlib.sha256(npz_path.read_bytes()).hexdigest(),
                mat_sha256=hashlib.sha256(mat_path.read_bytes()).hexdigest(),
                **ranking(y, estimator.score_samples(blocks)),
            )
        )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
