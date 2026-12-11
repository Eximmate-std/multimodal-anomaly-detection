"""Evaluate the unchanged author MFIOD model with the project's shared metrics."""

import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from mfiod import MFIOD
from mkmad_followup_benchmarks import DATASETS, METRIC_FIELDS
from reproducing_paper_results import PAPER_LAMBDAS
from thesis_pilot import ranking

PAPER_PT = {
    "hepatitis_2_9_variant1": 1.0,
    "german_1_14_variant1": 6 / 14,
    "cardiotocography_2and3_33_variant1": 6 / 33,
    "diabetes_tested_positive_26_variant1": 20 / 26,
    "heart270_2_16_variant1": 15 / 16,
    "lymphography": 5 / 6,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--datasets", nargs="+", choices=list(PAPER_PT), default=list(DATASETS)
    )
    args = parser.parse_args()
    fields = [
        "dataset",
        "sha256",
        "protocol",
        "batch_size",
        "lambdas",
        "paper_pt",
        "author_sort_pt",
        "seconds",
        *METRIC_FIELDS,
    ]
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for dataset in args.datasets:
            path = args.data / f"{dataset}.npz"
            with np.load(path, allow_pickle=False) as data:
                x, y = data["X"], data["y"]
                nominal = data["nominals"].astype(bool)
            start = perf_counter()
            model = MFIOD(lambdas=PAPER_LAMBDAS[dataset], device="cpu", batch_size=256)
            scores = model.fit(x, nominals=nominal).predict_score()
            t = int(y.sum())
            author_pt = float(y[np.argsort(scores)[-t:]].mean())
            row = ranking(y, scores)
            writer.writerow(
                {
                    "dataset": dataset,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "protocol": "transductive_full_benchmark",
                    "batch_size": 256,
                    "lambdas": PAPER_LAMBDAS[dataset],
                    "paper_pt": PAPER_PT[dataset],
                    "author_sort_pt": author_pt,
                    "seconds": perf_counter() - start,
                    **{key: row[key] for key in METRIC_FIELDS},
                }
            )
            stream.flush()
            print(
                f"{dataset}: AP={row['average_precision']:.6f}, P(t)={row['pt']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
