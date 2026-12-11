"""Two-source LANL host-hour pilot on matching chronological file slices."""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from mad.evaluation.classification import evaluate_ranking, validation_threshold

HOUR = 3600
TRAIN_END = 12
TEST_START = 40
TEST_END = 48
SPLITS = ("train", "validation", "test")
SEEDS = (17, 42, 2025)


def later_slices(root, extended):
    if not extended:
        return ()
    available = tuple(
        (a, b)
        for a, b in ((124, 138), (294, 307))
        if (root / f"flows_h{a}_{b}.txt").is_file()
    )
    if not available:
        raise FileNotFoundError("No later LANL flow slices are available")
    return available


def load(root, full=False, prefix=False, extended=False, incoming=False):
    dns, flows, redteam = (
        str(root / f"{name}.txt") for name in ("dns", "flows", "redteam")
    )
    flow_paths = [flows, str(root / "flows_test.txt")]
    if full:
        dns += ".gz"
        flow_paths = [flows + ".gz"]
    if prefix:
        flow_paths = [str(root / "flows_prefix.txt")]
    later = later_slices(root, extended)
    flow_paths.extend(str(root / f"flows_h{a}_{b}.txt") for a, b in later)
    with duckdb.connect() as c:
        c.execute("SET threads=4")
        c.read_csv(
            dns,
            header=False,
            columns={"ts": "BIGINT", "host": "VARCHAR", "peer": "VARCHAR"},
            ignore_errors=True,
            delimiter=",",
        ).create_view("dns_events")
        c.read_csv(
            flow_paths,
            header=False,
            delimiter=",",
            ignore_errors=True,
            columns={
                "ts": "BIGINT",
                "duration": "BIGINT",
                "host": "VARCHAR",
                "source_port": "VARCHAR",
                "peer": "VARCHAR",
                "port": "VARCHAR",
                "protocol": "VARCHAR",
                "packets": "BIGINT",
                "bytes": "BIGINT",
            },
        ).create_view("flow_events")
        c.read_csv(
            redteam,
            header=False,
            delimiter=",",
            columns={
                "ts": "BIGINT",
                "account": "VARCHAR",
                "host": "VARCHAR",
                "peer": "VARCHAR",
            },
        ).create_view("labels")
        if full:
            early_end, test_start, test_end = 14 * 24, 14 * 24, 30 * 24
        elif prefix:
            early_end, test_start, test_end = 36, 36, 90
            if later:
                expected = {hour for a, b in later for hour in range(a, b)}
                observed = c.execute(
                    "SELECT DISTINCT ts // 3600 FROM flow_events WHERE ts >= 124 * 3600"
                ).fetchall()
                if {row[0] for row in observed} != expected:
                    raise ValueError(
                        "Later flow slices do not cover precisely the requested hours"
                    )
            for table in ("dns_events", "flow_events"):
                maximum = c.execute(f"SELECT max(ts) // 3600 FROM {table}").fetchall()[
                    0
                ][0]
                required = later[-1][1] if later and table == "dns_events" else test_end
                if maximum < required:
                    raise ValueError(f"Incomplete {table} prefix")
        else:
            early_end, latest_dns, test_hours, latest_flows = c.execute(
                """
                SELECT (SELECT max(ts) // 3600 FROM flow_events WHERE ts < ?),
                       (SELECT max(ts) // 3600 FROM dns_events),
                       (SELECT count(DISTINCT ts // 3600) FROM flow_events
                        WHERE ts >= ? AND ts < ?),
                       (SELECT max(ts) // 3600 FROM flow_events)
                """,
                [TEST_START * HOUR, TEST_START * HOUR, TEST_END * HOUR],
            ).fetchall()[0]
            if early_end <= TRAIN_END or latest_dns < TEST_END:
                raise ValueError(
                    f"Insufficient flow or DNS coverage: {early_end}, {latest_dns}"
                )
            if test_hours != TEST_END - TEST_START or latest_flows < TEST_END:
                raise ValueError(
                    f"Unexpected coverage of the held-out flows: {test_hours} hours"
                )
            test_start, test_end = TEST_START, TEST_END
        intervals = ((0, early_end), (test_start, test_end), *later)
        hours = sorted({hour for start, end in intervals for hour in range(start, end)})
        c.register("covered_hours", pd.DataFrame({"h": hours}))
        flow_projection = "SELECT *, false AS incoming FROM flow_events"
        if incoming:
            flow_projection += """
                UNION ALL
                SELECT ts, duration, peer AS host, port AS source_port, host AS peer,
                       source_port AS port, protocol, packets, bytes, true AS incoming
                FROM flow_events WHERE peer <> host
            """
        frame = c.execute(
            f"""
            WITH d AS (
                SELECT ts // 3600 AS h, host, count(*) AS dns_count,
                       count(DISTINCT peer) AS dns_peers
                FROM dns_events WHERE ts // 3600 IN (SELECT h FROM covered_hours)
                  AND host NOT IN ('?', '')
                GROUP BY h, host
            ), f AS (
                SELECT ts // 3600 AS h, host, count(*) AS flow_count,
                       count(DISTINCT peer) AS flow_peers, sum(packets) AS flow_packets,
                       sum(bytes) AS flow_bytes, count(DISTINCT port) AS flow_ports,
                       count(*) FILTER (WHERE incoming) AS flow_incoming
                FROM ({flow_projection})
                WHERE ts // 3600 IN (SELECT h FROM covered_hours)
                  AND host NOT IN ('?', '')
                GROUP BY h, host
            )
            SELECT *
            FROM d FULL OUTER JOIN f USING (h, host)
            ORDER BY h, host
            """,
        ).df()
        known = c.execute(
            "SELECT DISTINCT ts // 3600 AS h, host FROM labels "
            "WHERE ts // 3600 IN (SELECT h FROM covered_hours)",
        ).df()
    frame = frame.merge(
        known.assign(label=1), on=["h", "host"], how="left", validate="one_to_one"
    )
    frame["label"] = frame["label"].fillna(0).astype("int8")
    return frame, known, early_end


def kernels(a, b):
    dns = rbf_kernel(a["dns"], b["dns"], gamma=1 / a["dns"].shape[1])
    flows = rbf_kernel(a["flow"], b["flow"], gamma=1 / a["flow"].shape[1])
    return {
        "dns": dns,
        "flows": flows,
        "kernel_mean": (dns + flows) / 2,
        "kernel_product": dns * flows,
    }


def run(root, output, full=False, prefix=False, extended=False, incoming=False):
    later = later_slices(root, extended)
    frame, known, early_end = load(
        root, full=full, prefix=prefix, extended=extended, incoming=incoming
    )
    train_end, test_start, test_end = (
        (7 * 24, 14 * 24, 30 * 24) if full else (TRAIN_END, TEST_START, TEST_END)
    )
    if prefix:
        train_end, test_start, test_end = 24, 36, 90
    mask = {
        "train": frame.h.lt(train_end),
        "validation": frame.h.ge(train_end) & frame.h.lt(early_end),
        "test": frame.h.ge(test_start) & frame.h.lt(test_end),
    }
    for a, b in later:
        mask["test"] |= frame.h.ge(a) & frame.h.lt(b)
    sizes = {s: int(v.sum()) for s, v in mask.items()}
    if min(sizes.values()) == 0:
        raise ValueError(f"Empty LANL partition: {sizes}")
    labels = {s: frame.loc[v, "label"].to_numpy() for s, v in mask.items()}
    data = {s: {} for s in SPLITS}
    for group in ("dns", "flow"):
        columns = frame.columns[frame.columns.str.startswith(group + "_")]
        if group == "flow" and not incoming:
            columns = columns.drop("flow_incoming")
        values = np.log1p(frame[columns].fillna(0).to_numpy(float))
        scale = StandardScaler().fit(values[mask["train"]])
        for split in SPLITS:
            data[split][group] = scale.transform(values[mask[split]])
    rows = []
    cap = min(sizes["train"], 1500)
    for seed in SEEDS:
        ids = np.sort(
            np.random.default_rng(seed).choice(sizes["train"], cap, replace=False)
        )
        reference = {group: x[ids] for group, x in data["train"].items()}
        fitted = {
            name: OneClassSVM(kernel="precomputed", nu=0.01).fit(gram)
            for name, gram in kernels(reference, reference).items()
        }
        supports = np.unique(np.concatenate([m.support_ for m in fitted.values()]))
        reduced_reference = {
            name: values[supports] for name, values in reference.items()
        }
        coefficients = {
            name: (np.searchsorted(supports, model.support_), model.dual_coef_[0])
            for name, model in fitted.items()
        }
        scores = {name: {} for name in fitted}
        for split in ("validation", "test"):
            for name in fitted:
                scores[name][split] = np.empty(sizes[split])
            for start in range(0, sizes[split], 512):
                batch = slice(start, start + 512)
                query = {name: x[batch] for name, x in data[split].items()}
                for name, gram in kernels(query, reduced_reference).items():
                    support_positions, weights = coefficients[name]
                    estimate = -(
                        gram[:, support_positions] @ weights
                        + fitted[name].intercept_[0]
                    )
                    if start == 0:
                        original = kernels(
                            {m: x[:8] for m, x in query.items()}, reference
                        )
                        expected = -fitted[name].decision_function(original[name])
                        np.testing.assert_allclose(estimate[:8], expected, atol=1e-10)
                    scores[name][split][batch] = estimate
        for name, by_split in scores.items():
            cut = validation_threshold(by_split["validation"])
            for split, score in by_split.items():
                if full or prefix:
                    subset = frame.loc[mask[split], ["dns_count", "flow_count"]]
                    covered = subset.notna().all(axis=1).to_numpy()
                    if covered.any():
                        rows.append(
                            dict(
                                model=name,
                                seed=seed,
                                split=split,
                                cohort="both_sources",
                                **evaluate_ranking(
                                    labels[split][covered],
                                    score[covered],
                                    threshold=cut,
                                ),
                            )
                        )
                rows.append(
                    dict(
                        model=name,
                        seed=seed,
                        split=split,
                        cohort="all",
                        **evaluate_ranking(labels[split], score, threshold=cut),
                    )
                )
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    source = (
        "https://huggingface.co/datasets/Taqui/lanl-cyber-datasets/tree/main/lanl-2015"
    )
    positive = frame.loc[frame.label.eq(1)]
    files = {}
    names = (
        ("dns.txt.gz", "flows.txt.gz", "redteam.txt")
        if full
        else ("dns.txt", "flows.txt", "flows_test.txt", "redteam.txt")
    )
    if prefix:
        names = ("dns.txt", "flows_prefix.txt.gz", "flows_prefix.txt", "redteam.txt")
    names += tuple(f"flows_h{a}_{b}.txt" for a, b in later)
    for name in names:
        path = root / name
        with path.open("rb") as stream:
            files[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "source": source,
                "files": files,
                "additional_test_intervals": later,
                "additional_test_byte_ranges": {
                    f"flows_h{a}_{b}.txt": (root / f"flows_h{a}_{b}.range")
                    .read_text()
                    .strip()
                    for a, b in later
                },
                "archive_mode": full,
                "compressed_prefix_mode": prefix,
                "test_flows_byte_range_end_exclusive": (
                    None if full else (root / "flows_test.range").read_text().strip()
                ),
                "split_elapsed_hours": {
                    "train": [0, train_end],
                    "validation": [train_end, early_end],
                    "test": [test_start, test_end],
                },
                "distinct_redteam_hosts_by_split": {
                    s: int(frame.loc[v & frame.label.eq(1), "host"].nunique())
                    for s, v in mask.items()
                },
                "n_windows": sizes,
                "positive_windows": {s: int(y.sum()) for s, y in labels.items()},
                "redteam_source_host_hours_in_period": len(known),
                "redteam_source_host_hours_covered": int(frame.label.sum()),
                "redteam_distinct_source_hosts_covered": int(positive.host.nunique()),
                "redteam_windows_by_source_coverage": {
                    "dns": int(positive.dns_count.notna().sum()),
                    "flows": int(positive.flow_count.notna().sum()),
                    "both": int(
                        positive[["dns_count", "flow_count"]].notna().all(axis=1).sum()
                    ),
                },
                "zero_fill": "no source records for an otherwise observed host-hour",
                "unit": "computer by elapsed hour, redteam source marks the target",
                "includes_incoming_flows": incoming,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/lanl/pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--incoming", action="store_true")
    args = parser.parse_args()
    if args.extended and not args.prefix:
        parser.error("--extended requires --prefix")
    if args.full and args.prefix:
        parser.error("choose either --full or --prefix")
    run(
        args.data,
        args.output,
        full=args.full,
        prefix=args.prefix,
        extended=args.extended,
        incoming=args.incoming,
    )
