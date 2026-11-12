from pathlib import Path

import pandas as pd
import duckdb

from scripts.validate_cert_observables import run_validation


def _write_fixture(events_dir: Path, observable_csv: Path) -> None:
    events_dir.mkdir(parents=True)
    connection = duckdb.connect()
    try:
        parquet_path = (events_dir / "events.parquet").as_posix()
        escaped_path = parquet_path.replace("'", "''")
        connection.execute(
            f"""
            COPY (
                SELECT
                    'device' AS source,
                    '{{Q1U6-Z0VP50BW-1523RIES}}' AS event_id,
                    TIMESTAMP '2010-06-10 15:18:19' AS timestamp,
                    'CSC0217' AS event_user,
                    'PC-6377' AS pc
            )
            TO '{escaped_path}'
            (FORMAT PARQUET)
            """
        )
    finally:
        connection.close()

    pd.DataFrame(
        [
            {
                "source": "device",
                "event_id": "q1u6-z0vp50bw-1523ries",
                "source_timestamp": "06/10/2010 15:18:19",
                "source_user": "CSC0217",
                "source_pc": "PC-6377",
            }
        ]
    ).to_csv(observable_csv, index=False)


def test_run_validation_matches_normalized_cert_id(tmp_path: Path) -> None:
    events_dir = tmp_path / "events"
    observable_csv = tmp_path / "observable.csv"
    output_dir = tmp_path / "report"
    _write_fixture(events_dir, observable_csv)

    report = run_validation(events_dir, observable_csv, output_dir)

    assert report["event_rows"] == 1
    assert report["observable_keys"] == 1
    assert report["matched_keys"] == 1
    assert report["unmatched_keys"] == 0
    assert report["timestamp_mismatches"] == 0
    assert report["user_mismatches"] == 0
    assert report["pc_mismatches"] == 0
    assert report["passed"] is True
    assert (output_dir / "observable_validation.json").is_file()
    assert (output_dir / "observable_validation_exceptions.csv").is_file()


def test_run_validation_fails_on_metadata_mismatch(tmp_path: Path) -> None:
    events_dir = tmp_path / "events"
    observable_csv = tmp_path / "observable.csv"
    output_dir = tmp_path / "report"
    _write_fixture(events_dir, observable_csv)

    frame = pd.read_csv(observable_csv)
    frame.loc[0, "source_user"] = "WRONG_USER"
    frame.to_csv(observable_csv, index=False)

    report = run_validation(events_dir, observable_csv, output_dir)

    assert report["matched_keys"] == 1
    assert report["user_mismatches"] == 1
    assert report["passed"] is False
