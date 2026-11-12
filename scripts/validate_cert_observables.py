"""Validate CERT observable ground-truth keys against event Parquet files.

The script streams the large Parquet dataset through DuckDB and keeps only the
7,323 (or otherwise small) observable keys in the join's build side. It never
materializes all 32.7M event IDs in Python or performs DISTINCT over the full
event table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mad.data.cert_matching import duplicate_keys, make_composite_key  # noqa: E402

REQUIRED_COLUMNS = {
    "source",
    "event_id",
    "source_timestamp",
    "source_user",
    "source_pc",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events-dir",
        type=Path,
        default=Path("data/processed/cert_r4.2/events"),
        help="Directory containing partitioned event Parquet files.",
    )
    parser.add_argument(
        "--observable-csv",
        type=Path,
        default=Path("reports/cert_audit/observable_matching.csv"),
        help="CERT observable matching CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/cert_validation"),
        help="Directory for JSON and CSV validation reports.",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-limit", default="4GB")
    return parser.parse_args()


def read_observables(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Observable CSV not found: {path}")

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Observable CSV is missing columns: {missing}")

    frame = frame.copy()
    frame["source"] = frame["source"].str.strip().str.lower()
    frame["normalized_event_id"] = frame["event_id"].map(
        lambda value: make_composite_key("", value)[1]
    )
    frame["expected_timestamp"] = pd.to_datetime(
        frame["source_timestamp"],
        format="%m/%d/%Y %H:%M:%S",
        errors="coerce",
    )
    if frame["expected_timestamp"].isna().any():
        bad = int(frame["expected_timestamp"].isna().sum())
        raise ValueError(f"{bad} observable timestamps could not be parsed")

    if (frame["source"] == "").any() or (
        frame["normalized_event_id"] == ""
    ).any():
        raise ValueError("Observable CSV contains empty source or event_id")

    keys = list(zip(frame["source"], frame["normalized_event_id"], strict=True))
    duplicates = duplicate_keys(keys)
    if duplicates:
        preview = duplicates[:10]
        raise ValueError(
            f"Observable CSV contains {len(duplicates)} duplicate composite "
            f"keys; examples: {preview}"
        )

    return frame[
        [
            "source",
            "event_id",
            "normalized_event_id",
            "expected_timestamp",
            "source_user",
            "source_pc",
        ]
    ]


def find_parquet_files(events_dir: Path) -> list[Path]:
    if not events_dir.is_dir():
        raise FileNotFoundError(f"Events directory not found: {events_dir}")
    files = sorted(events_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found under: {events_dir}")
    return files


def run_validation(
    events_dir: Path,
    observable_csv: Path,
    output_dir: Path,
    threads: int = 4,
    memory_limit: str = "4GB",
) -> dict[str, Any]:
    parquet_files = find_parquet_files(events_dir)
    observables = read_observables(observable_csv)

    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "cert_validation.duckdb"
    if db_path.exists():
        db_path.unlink()
    temp_dir = output_dir / "duckdb_temp"
    temp_dir.mkdir(exist_ok=True)

    con = duckdb.connect(str(db_path))
    try:
        con.execute(f"SET threads = {int(threads)}")
        con.execute(f"SET memory_limit = '{memory_limit}'")
        con.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")
        con.execute("SET preserve_insertion_order = false")
        con.register("observable_input", observables)

        parquet_glob = (events_dir / "**" / "*.parquet").as_posix()
        escaped_glob = parquet_glob.replace("'", "''")
        con.execute(
            f"""
            CREATE VIEW cert_events AS
            SELECT
                lower(trim(CAST(source AS VARCHAR))) AS source,
                event_id,
                lower(
                    replace(
                        replace(trim(CAST(event_id AS VARCHAR)), '{{', ''),
                        '}}',
                        ''
                    )
                ) AS normalized_event_id,
                CAST(timestamp AS TIMESTAMP) AS event_timestamp,
                CAST(event_user AS VARCHAR) AS event_user,
                CAST(pc AS VARCHAR) AS pc
            FROM read_parquet(
                '{escaped_glob}',
                union_by_name = true,
                hive_partitioning = false
            )
            """
        )

        event_count = con.execute(
            "SELECT COUNT(*) FROM cert_events"
        ).fetchone()[0]

        # Use an INNER JOIN for the large scan so DuckDB can build its hash
        # table from the small observable side. Complete the key universe with
        # a second join between two small tables; avoid a large-side LEFT JOIN.
        con.execute(
            """
            CREATE TEMP TABLE matched_observable_rows AS
            SELECT
                o.source,
                o.normalized_event_id,
                COUNT(e.event_id) AS parquet_rows,
                COUNT(*) FILTER (
                    WHERE e.event_timestamp != o.expected_timestamp
                ) AS timestamp_mismatches,
                COUNT(*) FILTER (
                    WHERE e.event_user != o.source_user
                ) AS user_mismatches,
                COUNT(*) FILTER (
                    WHERE e.pc != o.source_pc
                ) AS pc_mismatches
            FROM cert_events AS e
            INNER JOIN observable_input AS o
              ON e.source = o.source
             AND e.normalized_event_id = o.normalized_event_id
            GROUP BY o.source, o.normalized_event_id
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE observable_probe AS
            SELECT
                o.source,
                o.normalized_event_id,
                COALESCE(m.parquet_rows, 0) AS parquet_rows,
                COALESCE(m.timestamp_mismatches, 0) AS timestamp_mismatches,
                COALESCE(m.user_mismatches, 0) AS user_mismatches,
                COALESCE(m.pc_mismatches, 0) AS pc_mismatches
            FROM observable_input AS o
            LEFT JOIN matched_observable_rows AS m
              USING (source, normalized_event_id)
            """
        )

        summary = con.execute(
            """
            SELECT
                COUNT(*) AS observable_keys,
                COUNT(*) FILTER (WHERE parquet_rows > 0) AS matched_keys,
                COUNT(*) FILTER (WHERE parquet_rows = 0) AS unmatched_keys,
                COUNT(*) FILTER (WHERE parquet_rows > 1) AS non_unique_keys,
                COALESCE(SUM(parquet_rows), 0) AS matched_parquet_rows,
                COALESCE(SUM(timestamp_mismatches), 0) AS timestamp_mismatches,
                COALESCE(SUM(user_mismatches), 0) AS user_mismatches,
                COALESCE(SUM(pc_mismatches), 0) AS pc_mismatches
            FROM observable_probe
            """
        ).fetchone()

        per_source = con.execute(
            """
            SELECT
                source,
                COUNT(*) AS observable_keys,
                COUNT(*) FILTER (WHERE parquet_rows > 0) AS matched_keys,
                COUNT(*) FILTER (WHERE parquet_rows = 0) AS unmatched_keys,
                COALESCE(SUM(parquet_rows), 0) AS parquet_rows
            FROM (
                SELECT o.source, p.parquet_rows
                FROM observable_input AS o
                JOIN observable_probe AS p
                  USING (source, normalized_event_id)
            )
            GROUP BY source
            ORDER BY source
            """
        ).fetchall()

        exceptions = con.execute(
            """
            SELECT
                o.source,
                o.event_id,
                o.normalized_event_id,
                p.parquet_rows,
                p.timestamp_mismatches,
                p.user_mismatches,
                p.pc_mismatches
            FROM observable_input AS o
            JOIN observable_probe AS p
              USING (source, normalized_event_id)
            WHERE p.parquet_rows != 1
               OR p.timestamp_mismatches > 0
               OR p.user_mismatches > 0
               OR p.pc_mismatches > 0
            ORDER BY o.source, o.event_id
            """
        ).df()

        keys = [
            "observable_keys",
            "matched_keys",
            "unmatched_keys",
            "non_unique_keys",
            "matched_parquet_rows",
            "timestamp_mismatches",
            "user_mismatches",
            "pc_mismatches",
        ]
        report: dict[str, Any] = {
            "dataset": "CERT r4.2",
            "events_directory": str(events_dir),
            "observable_csv": str(observable_csv),
            "parquet_files": len(parquet_files),
            "event_rows": int(event_count),
            **{key: int(value) for key, value in zip(keys, summary, strict=True)},
            "per_source": [
                {
                    "source": row[0],
                    "observable_keys": int(row[1]),
                    "matched_keys": int(row[2]),
                    "unmatched_keys": int(row[3]),
                    "matched_parquet_rows": int(row[4]),
                }
                for row in per_source
            ],
            "passed": bool(
                summary[0] == summary[1]
                and summary[2] == 0
                and summary[3] == 0
                and summary[5] == 0
                and summary[6] == 0
                and summary[7] == 0
            ),
        }

        (output_dir / "observable_validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        exceptions.to_csv(
            output_dir / "observable_validation_exceptions.csv",
            index=False,
        )
        return report
    finally:
        con.close()


def main() -> int:
    args = parse_args()
    report = run_validation(
        events_dir=args.events_dir.resolve(),
        observable_csv=args.observable_csv.resolve(),
        output_dir=args.output_dir.resolve(),
        threads=args.threads,
        memory_limit=args.memory_limit,
    )

    print(f"Parquet files: {report['parquet_files']}")
    print(f"Event rows: {report['event_rows']:,}")
    print(f"Observable keys: {report['observable_keys']:,}")
    print(f"Matched keys: {report['matched_keys']:,}")
    print(f"Unmatched keys: {report['unmatched_keys']:,}")
    print(f"Non-unique keys: {report['non_unique_keys']:,}")
    print(f"Timestamp mismatches: {report['timestamp_mismatches']:,}")
    print(f"User mismatches: {report['user_mismatches']:,}")
    print(f"PC mismatches: {report['pc_mismatches']:,}")
    print(f"Report: {(args.output_dir / 'observable_validation.json').resolve()}")
    exceptions_path = (
        args.output_dir / "observable_validation_exceptions.csv"
    ).resolve()
    print(f"Exceptions: {exceptions_path}")
    print(f"Validation passed: {report['passed']}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
