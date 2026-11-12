from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVENTS = ROOT / "data" / "processed" / "cert_r4.2" / "events"
DEFAULT_OBSERVABLE = ROOT / "reports" / "cert_audit" / "observable_matching.csv"
DEFAULT_INTERVALS = ROOT / "reports" / "cert_audit" / "ground_truth_intervals.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "cert_r4.2" / "model_ready_v2"
MODALITIES = ("logon", "device", "http", "email", "file")
WINDOWS = {"1h": "1 hour", "4h": "4 hours", "1d": "1 day"}


def quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def normalize_id_sql(expression: str) -> str:
    value = f"trim(CAST({expression} AS VARCHAR))"
    unwrapped = (
        f"CASE WHEN starts_with({value}, chr(123)) "
        f"AND ends_with({value}, chr(125)) "
        f"THEN substr({value}, 2, length({value}) - 2) ELSE {value} END"
    )
    return f"lower({unwrapped})"


def create_temp_table_from_query(
    con: duckdb.DuckDBPyConnection, relation: str, query: str
) -> None:
    """Materialize a SELECT query as a named temporary DuckDB table."""
    con.execute(f"CREATE TEMP TABLE {relation} AS {query}")


def list_parquet(directory: Path) -> list[Path]:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet fragments found under {directory}")
    return files


def parquet_list(files: list[Path]) -> str:
    return "[" + ", ".join(quote(path) for path in files) + "]"


def chronological_cutoffs(
    con: duckdb.DuckDBPyConnection, relation: str
) -> tuple[Any, Any, int]:
    dates = [
        row[0]
        for row in con.execute(
            f"SELECT DISTINCT CAST(window_start AS DATE) AS d "
            f"FROM {relation} ORDER BY d"
        ).fetchall()
    ]
    if len(dates) < 10:
        raise RuntimeError(
            f"Only {len(dates)} active dates in {relation}; at least 10 required."
        )
    train_index = max(1, math.floor(len(dates) * 0.70))
    validation_index = max(train_index + 1, math.floor(len(dates) * 0.85))
    validation_index = min(validation_index, len(dates) - 1)
    return dates[train_index - 1], dates[validation_index - 1], len(dates)


def prepare(
    events_dir: Path = DEFAULT_EVENTS,
    observable_file: Path = DEFAULT_OBSERVABLE,
    intervals_file: Path = DEFAULT_INTERVALS,
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    overwrite: bool = False,
    memory_limit: str = "8GB",
    threads: int = 4,
    expected_observables: int | None = 7_323,
    expected_incidents: int | None = 70,
) -> dict[str, Any]:
    events_dir = events_dir.resolve()
    observable_file = observable_file.resolve()
    intervals_file = intervals_file.resolve()
    output_dir = output_dir.resolve()
    for path in (events_dir, observable_file, intervals_file):
        if not path.exists():
            raise FileNotFoundError(path)
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"{output_dir} already exists; pass --overwrite to replace it."
        )

    staging = output_dir.with_name(output_dir.name + ".building")
    if staging.exists():
        shutil.rmtree(staging)
    for name in ("features", "labels", "splits", "reports", "duckdb_temp"):
        (staging / name).mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET memory_limit = {quote(memory_limit)}")
        con.execute(f"SET threads = {int(threads)}")
        con.execute("SET preserve_insertion_order = false")
        con.execute("SET temp_directory = " + quote(staging / "duckdb_temp"))
        files = list_parquet(events_dir)
        con.execute(
            "CREATE VIEW events_raw AS SELECT * FROM read_parquet("
            + parquet_list(files)
            + ", union_by_name = true)"
        )
        columns = {
            row[0]
            for row in con.execute("DESCRIBE SELECT * FROM events_raw").fetchall()
        }
        required = {"timestamp", "source", "event_id", "event_user", "pc"}
        missing = required - columns
        if missing:
            raise RuntimeError(
                f"Events are missing required columns: {sorted(missing)}"
            )
        total_events = con.execute("SELECT COUNT(*) FROM events_raw").fetchone()[0]
        if not total_events:
            raise RuntimeError("Input event dataset is empty.")

        con.execute(
            "CREATE TEMP TABLE observable_raw AS SELECT * FROM read_csv_auto("
            + quote(observable_file)
            + ", header=true, all_varchar=true, sample_size=-1)"
        )
        obs_columns = {
            row[0]
            for row in con.execute("DESCRIBE SELECT * FROM observable_raw").fetchall()
        }
        required_obs = {
            "source",
            "event_id",
            "matched",
            "scenario",
            "incident_user",
            "detail_file",
            "detail_line",
            "detail_user",
            "source_user",
            "source_pc",
            "source_timestamp",
        }
        if required_obs - obs_columns:
            raise RuntimeError(
                "Observable mapping missing columns: "
                f"{sorted(required_obs - obs_columns)}"
            )
        bad_match_flags = con.execute(
            "SELECT COUNT(*) FROM observable_raw WHERE lower(trim(matched)) <> 'true'"
        ).fetchone()[0]
        if bad_match_flags:
            raise RuntimeError(f"Found {bad_match_flags} non-matched mapping rows.")

        obs_id = normalize_id_sql("event_id")
        con.execute(
            """
            CREATE TEMP TABLE observable AS
            SELECT
                lower(trim(source)) AS source_key,
                """
            + obs_id
            + """
                AS event_id_key,
                try_cast(scenario AS INTEGER) AS scenario,
                trim(incident_user) AS incident_user,
                trim(detail_file) AS incident_id,
                try_cast(detail_line AS BIGINT) AS detail_line,
                trim(detail_user) AS detail_user,
                lower(trim(source_user)) AS source_user,
                trim(source_pc) AS source_pc,
                try_strptime(trim(source_timestamp), '%m/%d/%Y %H:%M:%S')
                    AS source_timestamp
            FROM observable_raw
            """
        )
        obs_count, unique_obs = con.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT source_key || chr(31) || event_id_key)
            FROM observable
            """
        ).fetchone()
        if obs_count != unique_obs:
            raise RuntimeError(
                "Duplicate (source, normalized event_id) keys in mapping."
            )
        if expected_observables is not None and obs_count != expected_observables:
            raise RuntimeError(
                "Expected "
                f"{expected_observables} observable records, found {obs_count}."
            )

        con.execute(
            """
            CREATE TEMP TABLE intervals AS
            SELECT
                lower(trim(CAST(user AS VARCHAR))) AS user_key,
                try_strptime(trim(CAST("start" AS VARCHAR)), '%m/%d/%Y %H:%M:%S')
                    AS start_ts,
                try_strptime(trim(CAST("end" AS VARCHAR)), '%m/%d/%Y %H:%M:%S')
                    AS end_ts,
                try_cast(scenario AS INTEGER) AS scenario
            FROM read_csv_auto(
            """
            + quote(intervals_file)
            + """, header=true, all_varchar=true, sample_size=-1)
            """
        )
        invalid_intervals = con.execute(
            """
            SELECT COUNT(*) FROM intervals
            WHERE user_key = '' OR start_ts IS NULL OR end_ts IS NULL
               OR end_ts < start_ts
            """
        ).fetchone()[0]
        if invalid_intervals:
            raise RuntimeError(f"Found {invalid_intervals} invalid incident intervals.")
        interval_count = con.execute("SELECT COUNT(*) FROM intervals").fetchone()[0]
        if expected_incidents is not None and interval_count != expected_incidents:
            raise RuntimeError(
                "Expected "
                f"{expected_incidents} incident intervals, found {interval_count}."
            )

        event_id = normalize_id_sql("e.event_id")
        con.execute(
            """
            CREATE TEMP TABLE labeled_events AS
            SELECT
                CAST(e.timestamp AS TIMESTAMP) AS event_ts,
                lower(trim(CAST(e.source AS VARCHAR))) AS source,
                CAST(e.event_user AS VARCHAR) AS user_id,
                CAST(e.pc AS VARCHAR) AS pc,
                """
            + event_id
            + """
                AS normalized_event_id,
                CASE WHEN o.event_id_key IS NULL THEN 0 ELSE 1 END::TINYINT
                    AS observable_label,
                CASE WHEN EXISTS (
                    SELECT 1 FROM intervals i
                    WHERE i.user_key = lower(trim(CAST(e.event_user AS VARCHAR)))
                      AND CAST(e.timestamp AS TIMESTAMP) BETWEEN i.start_ts AND i.end_ts
                ) THEN 1 ELSE 0 END::TINYINT AS incident_overlap,
                o.scenario AS observable_scenario,
                o.incident_user,
                o.incident_id,
                o.detail_line,
                o.detail_user
            FROM events_raw e
            LEFT JOIN observable o
              ON lower(trim(CAST(e.source AS VARCHAR))) = o.source_key
             AND """
            + event_id
            + """ = o.event_id_key
            WHERE e.timestamp IS NOT NULL
              AND e.event_user IS NOT NULL
              AND trim(CAST(e.event_user AS VARCHAR)) <> ''
            """
        )
        matched = con.execute(
            "SELECT COUNT(*) FROM labeled_events WHERE observable_label=1"
        ).fetchone()[0]
        if matched != obs_count:
            raise RuntimeError(
                f"Observable join matched {matched} rows, expected {obs_count}."
            )
        duplicate_source_keys = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT source, normalized_event_id
                FROM labeled_events
                WHERE observable_label=1
                GROUP BY source, normalized_event_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        if duplicate_source_keys:
            raise RuntimeError(
                "A mapped observable key matched multiple source events."
            )

        metadata_mismatches = con.execute(
            """
            SELECT COUNT(*)
            FROM events_raw e
            JOIN observable o
              ON lower(trim(CAST(e.source AS VARCHAR))) = o.source_key
             AND """
            + event_id
            + """ = o.event_id_key
            WHERE (
                lower(trim(CAST(e.event_user AS VARCHAR)))
                    IS DISTINCT FROM o.source_user
                OR trim(CAST(e.pc AS VARCHAR)) IS DISTINCT FROM o.source_pc
                OR CAST(e.timestamp AS TIMESTAMP) IS DISTINCT FROM o.source_timestamp
            )
            """
        ).fetchone()[0]
        if metadata_mismatches:
            raise RuntimeError(
                f"Observable mapping metadata mismatches: {metadata_mismatches}."
            )

        event_map = staging / "labels" / "observable_event_map.parquet"
        con.execute(
            """
            COPY (
                SELECT event_ts, source, user_id AS event_user,
                       normalized_event_id, incident_user, incident_id,
                       detail_line, detail_user, observable_scenario
                FROM labeled_events
                WHERE observable_label=1
                ORDER BY event_ts, source, normalized_event_id
            ) TO """
            + quote(event_map)
            + " (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

        split_reports: dict[str, Any] = {}
        total_window_rows: dict[str, int] = {}
        for window_name, interval in WINDOWS.items():
            relation = f"windows_{window_name}"
            modality_count_sql = ", ".join(
                f"COUNT_IF(source='{m}')::BIGINT AS {m}_events" for m in MODALITIES
            )
            modality_after_hours_sql = ", ".join(
                f"COUNT_IF(source='{m}' AND "
                f"(hour(event_ts)<7 OR hour(event_ts)>=19))"
                f"::BIGINT AS {m}_after_hours_events"
                for m in MODALITIES
            )
            window_sql = f"""
                SELECT
                    md5(
                        user_id || '|' || CAST(window_start AS VARCHAR)
                        || '|{window_name}'
                    ) AS window_id,
                    user_id,
                    window_start,
                    window_start + INTERVAL '{interval}' AS window_end,
                    COUNT(*)::BIGINT AS total_events,
                    COUNT(DISTINCT source)::TINYINT AS active_modalities,
                    COUNT(DISTINCT pc)::BIGINT AS distinct_pcs,
                    COUNT(DISTINCT event_ts)::BIGINT AS distinct_event_timestamps,
                    date_diff('second', MIN(event_ts), MAX(event_ts))::BIGINT
                        AS activity_span_seconds,
                    COUNT_IF(hour(event_ts) < 7 OR hour(event_ts) >= 19)::BIGINT
                        AS after_hours_events,
                    COUNT_IF(isodow(event_ts) IN (6,7))::BIGINT AS weekend_events,
                    COUNT_IF(observable_label=1)::BIGINT AS observable_event_count,
                    COUNT_IF(incident_overlap=1)::BIGINT
                        AS incident_overlap_event_count,
                    MAX(observable_label)::TINYINT AS observable_label,
                    MAX(incident_overlap)::TINYINT AS incident_overlap,
                    string_agg(DISTINCT CAST(observable_scenario AS VARCHAR), ',')
                        FILTER (WHERE observable_label=1) AS observable_scenarios,
                    string_agg(DISTINCT incident_id, ',')
                        FILTER (WHERE observable_label=1) AS observable_incident_ids,
                    {modality_count_sql},
                    {modality_after_hours_sql}
                FROM (
                    SELECT *,
                        time_bucket(INTERVAL '{interval}', event_ts) AS window_start
                    FROM labeled_events
                )
                GROUP BY user_id, window_start
                """
            create_temp_table_from_query(con, relation, window_sql)
            rows = con.execute(f"SELECT COUNT(*) FROM {relation}").fetchone()[0]
            total_window_rows[window_name] = rows
            feature_columns = [
                "total_events",
                "active_modalities",
                "distinct_pcs",
                "distinct_event_timestamps",
                "activity_span_seconds",
                "after_hours_events",
                "weekend_events",
                *[f"{m}_events" for m in MODALITIES],
                *[f"{m}_after_hours_events" for m in MODALITIES],
            ]
            con.execute(
                f"COPY {relation} TO "
                + quote(staging / "features" / f"user_{window_name}.parquet")
                + " (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            con.execute(
                f"COPY (SELECT window_id, user_id, window_start, window_end, "
                f"observable_label, incident_overlap, observable_event_count, "
                f"incident_overlap_event_count, observable_scenarios, "
                f"observable_incident_ids, "
                f"CASE WHEN observable_label=1 THEN 'observable_positive' "
                f"ELSE 'unlabeled' END AS label_status FROM {relation}) TO "
                + quote(staging / "labels" / f"window_labels_{window_name}.parquet")
                + " (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

            window_event_map = (
                staging
                / "labels"
                / (f"observable_window_event_map_{window_name}.parquet")
            )
            con.execute(
                f"""
                COPY (
                    SELECT
                        w.window_id, w.user_id, w.window_start, w.window_end,
                        e.event_ts, e.source, e.normalized_event_id,
                        e.incident_user, e.incident_id, e.detail_line,
                        e.observable_scenario
                    FROM {relation} w
                    JOIN labeled_events e
                      ON e.user_id = w.user_id
                     AND time_bucket(INTERVAL '{interval}', e.event_ts) = w.window_start
                    WHERE e.observable_label=1
                    ORDER BY w.window_start, w.user_id, e.event_ts
                ) TO """
                + quote(window_event_map)
                + " (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

            train_end, validation_end, n_dates = chronological_cutoffs(con, relation)
            split_relation = f"{relation}_split"
            con.execute(
                f"""
                CREATE TEMP TABLE {split_relation} AS
                SELECT *,
                    CASE
                        WHEN CAST(window_start AS DATE) <= DATE {quote(train_end)}
                            THEN 'train'
                        WHEN CAST(window_start AS DATE) <= DATE {quote(validation_end)}
                            THEN 'validation'
                        ELSE 'test'
                    END AS split
                FROM {relation}
                """
            )
            for split in ("train", "validation", "test"):
                con.execute(
                    f"COPY (SELECT * FROM {split_relation} WHERE split='{split}') TO "
                    + quote(staging / "splits" / f"{window_name}_{split}.parquet")
                    + " (FORMAT PARQUET, COMPRESSION ZSTD)"
                )
            stats = con.execute(
                f"""
                SELECT split, COUNT(*) AS rows,
                       SUM(observable_label) AS observable_positive_windows,
                       AVG(observable_label) AS observable_prevalence,
                       SUM(incident_overlap) AS incident_overlap_windows,
                       AVG(incident_overlap) AS incident_overlap_prevalence,
                       MIN(window_start) AS min_window,
                       MAX(window_start) AS max_window
                FROM {split_relation}
                GROUP BY split
                ORDER BY CASE split WHEN 'train' THEN 1
                                    WHEN 'validation' THEN 2 ELSE 3 END
                """
            ).fetchall()
            split_reports[window_name] = {
                "strategy": "global_chronological_by_unique_active_calendar_dates",
                "unique_active_dates": n_dates,
                "train_end_date": str(train_end),
                "validation_end_date": str(validation_end),
                "splits": [
                    {
                        "split": row[0],
                        "rows": row[1],
                        "observable_positive_windows": row[2],
                        "observable_prevalence": row[3],
                        "incident_overlap_windows": row[4],
                        "incident_overlap_prevalence": row[5],
                        "min_window": str(row[6]),
                        "max_window": str(row[7]),
                    }
                    for row in stats
                ],
                "feature_columns": feature_columns,
            }

        matching_report = {
            "source_event_rows": total_events,
            "observable_mapping_rows": obs_count,
            "unique_observable_keys": unique_obs,
            "incident_intervals": interval_count,
            "matched_observable_event_rows": matched,
            "unmatched_observable_keys": obs_count - matched,
            "duplicate_observable_source_keys": duplicate_source_keys,
            "observable_metadata_mismatches": metadata_mismatches,
            "event_rows_with_valid_user_and_timestamp": con.execute(
                "SELECT COUNT(*) FROM labeled_events"
            ).fetchone()[0],
        }
        if matching_report["unmatched_observable_keys"] != 0:
            raise RuntimeError("Not all observable events were matched.")

        report = {
            "dataset": "CERT r4.2",
            "version": "model_ready_v2_stage1",
            "analysis_units": [
                "user × fixed 1-hour window",
                "user × fixed 4-hour window",
                "user × fixed 1-day window",
            ],
            "window_rows": total_window_rows,
            "matching_validation": matching_report,
            "temporal_splits": split_reports,
            "design_decisions": [
                (
                    "Only active user-windows containing at least one recorded "
                    "event are emitted."
                ),
                (
                    "No dense panel or synthetic zero-activity windows are created "
                    "because eligibility and source coverage are not fully established."
                ),
                (
                    "observable_label=1 means at least one exact detailed "
                    "observable event is present in the window."
                ),
                (
                    "observable_label=0 means no detailed observable event is "
                    "confirmed; it is not a verified benign label."
                ),
                (
                    "incident_overlap=1 is a separate coarse context label and "
                    "does not assert that every event is malicious."
                ),
                (
                    "Alternate-account observable events remain assigned to the "
                    "actual event_user window; incident_user is retained only "
                    "in the event mapping."
                ),
                (
                    "Window boundaries are fixed and aligned; each window is "
                    "assigned wholly by its start date to one chronological partition."
                ),
                (
                    "No random stratification, oversampling, SMOTE, or label-based "
                    "resampling is performed."
                ),
                "Identifiers and all labels are metadata, never model features.",
                (
                    "The source Parquet remains the event-level record; event maps "
                    "preserve exact event-to-window-to-incident provenance for "
                    "each window width."
                ),
            ],
            "limitations": [
                (
                    "Unlabelled windows are positive-unlabelled observations, "
                    "not confirmed normal."
                ),
                (
                    "The current primary split is chronological and may still "
                    "contain windows from the same incident in more than one partition."
                ),
                (
                    "Incident-disjoint evaluation is a separate sensitivity "
                    "protocol and is not substituted for temporal "
                    "deployment evaluation."
                ),
                (
                    "This stage creates count and temporal-activity foundations; "
                    "novelty, personal-history baselines and cross-modal sequence "
                    "features belong to stage 2."
                ),
                (
                    "LDAP and psychometric attributes are intentionally not added "
                    "to these first window features."
                ),
            ],
        }
        write_json(staging / "reports" / "stage1_report.json", report)
        write_json(
            staging / "features" / "feature_columns.json",
            {
                "dataset": "CERT r4.2",
                "feature_columns_by_window": {
                    key: value["feature_columns"]
                    for key, value in split_reports.items()
                },
                "metadata_columns": [
                    "window_id",
                    "user_id",
                    "window_start",
                    "window_end",
                    "split",
                    "observable_label",
                    "incident_overlap",
                    "observable_event_count",
                    "incident_overlap_event_count",
                    "observable_scenarios",
                    "observable_incident_ids",
                ],
                "forbidden_as_model_inputs": [
                    "window_id",
                    "user_id",
                    "window_start",
                    "window_end",
                    "split",
                    "observable_label",
                    "incident_overlap",
                    "observable_event_count",
                    "incident_overlap_event_count",
                    "observable_scenarios",
                    "observable_incident_ids",
                ],
            },
        )
        write_json(
            staging / "manifest.json",
            {
                "dataset": "CERT r4.2",
                "version": "model_ready_v2_stage1",
                "input_events_dir": str(events_dir),
                "observable_mapping": str(observable_file),
                "incident_intervals": str(intervals_file),
                "input_parquet_fragments": len(files),
                "source_event_rows": total_events,
                "window_rows": total_window_rows,
                "outputs": [
                    "features/user_1h.parquet",
                    "features/user_4h.parquet",
                    "features/user_1d.parquet",
                    "features/feature_columns.json",
                    "labels/observable_event_map.parquet",
                    "labels/observable_window_event_map_{1h,4h,1d}.parquet",
                    "labels/window_labels_1h.parquet",
                    "labels/window_labels_4h.parquet",
                    "labels/window_labels_1d.parquet",
                    "splits/{1h,4h,1d}_{train,validation,test}.parquet",
                    "reports/stage1_report.json",
                ],
            },
        )
    finally:
        con.close()

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(output_dir)
        shutil.rmtree(output_dir)
    staging.rename(output_dir)
    print(f"[prepare-cert-v2] Completed: {output_dir}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build event-preserving CERT r4.2 user-window datasets (stage 1)."
    )
    parser.add_argument("--events-dir", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--observable-file", type=Path, default=DEFAULT_OBSERVABLE)
    parser.add_argument("--intervals-file", type=Path, default=DEFAULT_INTERVALS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--expected-observables", type=int, default=7_323)
    parser.add_argument("--expected-incidents", type=int, default=70)
    parser.add_argument("--skip-release-count-check", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    prepare(
        events_dir=args.events_dir,
        observable_file=args.observable_file,
        intervals_file=args.intervals_file,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        memory_limit=args.memory_limit,
        threads=args.threads,
        expected_observables=(
            None if args.skip_release_count_check else args.expected_observables
        ),
        expected_incidents=(
            None if args.skip_release_count_check else args.expected_incidents
        ),
    )


if __name__ == "__main__":
    main()
