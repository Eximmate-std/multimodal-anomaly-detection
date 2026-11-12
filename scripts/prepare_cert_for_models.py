from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVENTS_DIR = ROOT / "data" / "processed" / "cert_r4.2" / "events"
DEFAULT_OBSERVABLE_FILE = ROOT / "reports" / "cert_audit" / "observable_matching.csv"
DEFAULT_INTERVALS_FILE = ROOT / "reports" / "cert_audit" / "ground_truth_intervals.csv"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "processed" / "cert_r4.2" / "model_ready"

LDAP_CATEGORICAL_COLUMNS = [
    "ldap_role",
    "ldap_business_unit",
    "ldap_functional_unit",
    "ldap_department",
    "ldap_team",
    "ldap_supervisor",
]


def log(message: str) -> None:
    print(f"[prepare-cert] {message}", flush=True)


def quote_sql(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def get_columns(con: duckdb.DuckDBPyConnection, relation: str) -> list[str]:
    return [
        row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
    ]


def normalize_id_sql(expression: str) -> str:
    """Normalize CERT IDs: trim, remove one surrounding brace pair, lowercase."""
    value = f"trim(CAST({expression} AS VARCHAR))"
    unwrapped = (
        f"CASE WHEN starts_with({value}, chr(123)) "
        f"AND ends_with({value}, chr(125)) "
        f"THEN substr({value}, 2, length({value}) - 2) "
        f"ELSE {value} END"
    )
    return f"lower({unwrapped})"


def parquet_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Parquet input directory does not exist: {directory}")
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found under: {directory}")
    return files


def parquet_list_sql(files: list[Path]) -> str:
    return "[" + ", ".join(quote_sql(path) for path in files) + "]"


def create_user_day_features(
    con: duckdb.DuckDBPyConnection,
    features_dir: Path,
) -> dict[str, Any]:
    """Aggregate corrected events into user × calendar-day feature vectors."""
    columns = set(get_columns(con, "corrected_events"))
    required = {"timestamp", "event_user", "source", "pc"}
    missing = required - columns
    if missing:
        raise RuntimeError(
            f"Corrected event view is missing columns: {sorted(missing)}"
        )

    expressions = [
        "COUNT(*)::BIGINT AS total_events",
        "COUNT(DISTINCT source)::BIGINT AS active_modalities",
        "COUNT(DISTINCT pc)::BIGINT AS distinct_pcs",
        (
            "COUNT_IF(hour(timestamp) < 7 OR hour(timestamp) >= 19)::BIGINT "
            "AS after_hours_events"
        ),
        "COUNT_IF(isodow(timestamp) IN (6, 7))::BIGINT AS weekend_events",
        "COUNT(DISTINCT hour(timestamp))::BIGINT AS distinct_active_hours",
        "AVG(hour(timestamp))::DOUBLE AS mean_event_hour",
        "STDDEV_SAMP(hour(timestamp))::DOUBLE AS std_event_hour",
        "COUNT_IF(incident_label = 1)::BIGINT AS incident_interval_events",
        "COUNT_IF(observable_label = 1)::BIGINT AS observable_events",
        "MAX(incident_label)::TINYINT AS incident_label",
        "MAX(observable_label)::TINYINT AS observable_label",
        (
            "string_agg(DISTINCT CAST(observable_scenario AS VARCHAR), ',') "
            "FILTER (WHERE observable_label = 1) AS observable_scenarios"
        ),
    ]

    for source in ("logon", "device", "http", "email", "file"):
        expressions.append(
            f"COUNT_IF(lower(CAST(source AS VARCHAR)) = '{source}')::BIGINT "
            f"AS {source}_events"
        )
        expressions.append(
            f"COUNT_IF(lower(CAST(source AS VARCHAR)) = '{source}' "
            "AND (hour(timestamp) < 7 OR hour(timestamp) >= 19))::BIGINT "
            f"AS {source}_after_hours_events"
        )

    if "activity" in columns:
        expressions.extend(
            [
                """
                COUNT_IF(lower(CAST(source AS VARCHAR)) = 'logon'
                    AND lower(trim(CAST(activity AS VARCHAR))) = 'logon')::BIGINT
                    AS logon_login_count
                """,
                """
                COUNT_IF(lower(CAST(source AS VARCHAR)) = 'logon'
                    AND lower(trim(CAST(activity AS VARCHAR))) = 'logoff')::BIGINT
                    AS logon_logoff_count
                """,
                """
                COUNT_IF(lower(CAST(source AS VARCHAR)) = 'device'
                    AND lower(trim(CAST(activity AS VARCHAR))) = 'connect')::BIGINT
                    AS device_connect_count
                """,
                """
                COUNT_IF(lower(CAST(source AS VARCHAR)) = 'device'
                    AND lower(trim(CAST(activity AS VARCHAR))) = 'disconnect')::BIGINT
                    AS device_disconnect_count
                """,
            ]
        )

    if "url" in columns:
        expressions.extend(
            [
                r"""
                COUNT(DISTINCT CASE
                    WHEN lower(CAST(source AS VARCHAR)) = 'http'
                    THEN NULLIF(regexp_extract(
                        lower(trim(CAST(url AS VARCHAR))),
                        '^([a-z][a-z0-9+.-]*://)?([^/:?#]+)',
                        2
                    ), '')
                END)::BIGINT AS http_unique_hosts
                """,
                """
                COUNT(DISTINCT CASE
                    WHEN lower(CAST(source AS VARCHAR)) = 'http'
                    THEN lower(trim(CAST(url AS VARCHAR)))
                END)::BIGINT AS http_unique_urls
                """,
                """
                COUNT_IF(lower(CAST(source AS VARCHAR)) = 'http'
                    AND lower(trim(CAST(url AS VARCHAR))) LIKE 'https://%')::BIGINT
                    AS http_https_events
                """,
            ]
        )

    if "size" in columns:
        expressions.extend(
            [
                """
                AVG(CASE WHEN lower(CAST(source AS VARCHAR)) = 'email'
                    THEN try_cast(size AS DOUBLE) END)::DOUBLE AS email_mean_size
                """,
                """
                MAX(CASE WHEN lower(CAST(source AS VARCHAR)) = 'email'
                    THEN try_cast(size AS DOUBLE) END)::DOUBLE AS email_max_size
                """,
                """
                SUM(CASE WHEN lower(CAST(source AS VARCHAR)) = 'email'
                    THEN try_cast(size AS DOUBLE) END)::DOUBLE AS email_total_size
                """,
            ]
        )

    if "attachments" in columns:
        expressions.append(
            """
            SUM(CASE WHEN lower(CAST(source AS VARCHAR)) = 'email'
                THEN COALESCE(try_cast(attachments AS DOUBLE), 0)
                ELSE 0 END)::DOUBLE AS email_attachments_sum
            """
        )

    if "filename" in columns:
        expressions.extend(
            [
                r"""
                COUNT(DISTINCT CASE
                    WHEN lower(CAST(source AS VARCHAR)) = 'file'
                    THEN regexp_extract(
                        lower(trim(CAST(filename AS VARCHAR))),
                        '[.]([^.]+)
                        1
                    )
                END)::BIGINT AS file_unique_extensions
                """,
                """
                COUNT(DISTINCT CASE
                    WHEN lower(CAST(source AS VARCHAR)) = 'file'
                    THEN lower(trim(CAST(filename AS VARCHAR)))
                END)::BIGINT AS file_unique_names
                """,
            ]
        )

    categorical_columns = [name for name in LDAP_CATEGORICAL_COLUMNS if name in columns]
    for name in categorical_columns:
        expressions.append(
            f"arg_max({quote_identifier(name)}, timestamp) AS {quote_identifier(name)}"
        )

    if "ldap_snapshot_date" in columns:
        expressions.append("MAX(ldap_snapshot_date) AS ldap_snapshot_date")

    con.execute(
        """
        CREATE TEMP TABLE user_day AS
        SELECT
            CAST(event_user AS VARCHAR) AS user_id,
            CAST(timestamp AS DATE) AS event_date,
        """
        + ",\n".join(expressions)
        + """
        FROM corrected_events
        WHERE event_user IS NOT NULL
          AND trim(CAST(event_user AS VARCHAR)) <> ''
          AND timestamp IS NOT NULL
        GROUP BY
            CAST(event_user AS VARCHAR),
            CAST(timestamp AS DATE)
        """
    )

    features_dir.mkdir(parents=True, exist_ok=True)
    con.execute(
        "COPY user_day TO "
        + quote_sql(features_dir / "user_day.parquet")
        + " (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    user_day_columns = get_columns(con, "user_day")
    target_and_metadata = {
        "user_id",
        "event_date",
        "incident_label",
        "observable_label",
        "observable_scenarios",
        "incident_interval_events",
        "observable_events",
    }
    numeric_features = [
        name
        for name in user_day_columns
        if name not in target_and_metadata
        and name not in categorical_columns
        and name != "ldap_snapshot_date"
    ]
    feature_metadata = {
        "dataset": "CERT r4.2",
        "analysis_unit": "user × calendar day",
        "numeric_features": numeric_features,
        "categorical_features": categorical_columns,
        "target_columns": [
            "incident_label",
            "observable_label",
            "incident_interval_events",
            "observable_events",
            "observable_scenarios",
        ],
        "identifier_columns": ["user_id", "event_date"],
        "excluded_from_model_inputs": [
            "user_id",
            "event_date",
            "incident_label",
            "observable_label",
            "incident_interval_events",
            "observable_events",
            "observable_scenarios",
            "scenario",
            "incident_user",
            "observable_incident_user",
            "observable_detail_file",
            "observable_detail_line",
            "observable_detail_user",
            "event_user_differs_from_incident_user",
            "event_id",
            "ldap_snapshot_date",
        ],
        "label_semantics": {
            "incident_label": (
                "1 if at least one event for this event_user occurred inside "
                "that user's CERT incident interval; coarse context, not proof "
                "that every event is malicious."
            ),
            "observable_label": (
                "1 if at least one event in this user-day is explicitly listed "
                "in the detailed CERT observable records."
            ),
        },
        "notes": [
            "Only user-days with at least one recorded event are included.",
            "Unlabelled user-days are not asserted to be normal.",
            "Observable events performed under another account are assigned to "
            "the event_user's user-day and remain observable positives.",
            "LDAP attributes come from the event-level backward as-of join.",
            "Psychometric attributes are deliberately excluded from the primary "
            "operational feature set.",
            "Fit imputers, encoders, scalers, feature selection and thresholds "
            "on train/validation only, never on test.",
        ],
    }
    write_json(features_dir / "feature_columns.json", feature_metadata)

    modality_columns = {
        "logon": [
            "logon_events",
            "logon_after_hours_events",
            "logon_login_count",
            "logon_logoff_count",
        ],
        "device": [
            "device_events",
            "device_after_hours_events",
            "device_connect_count",
            "device_disconnect_count",
        ],
        "http": [
            "http_events",
            "http_after_hours_events",
            "http_unique_hosts",
            "http_unique_urls",
            "http_https_events",
        ],
        "email": [
            "email_events",
            "email_after_hours_events",
            "email_mean_size",
            "email_max_size",
            "email_total_size",
            "email_attachments_sum",
        ],
        "file": [
            "file_events",
            "file_after_hours_events",
            "file_unique_extensions",
            "file_unique_names",
        ],
    }
    available = set(user_day_columns)
    for modality, requested in modality_columns.items():
        selected = [name for name in requested if name in available]
        output_columns = [
            "user_id",
            "event_date",
            *selected,
            "incident_label",
            "observable_label",
            "incident_interval_events",
            "observable_events",
            "observable_scenarios",
        ]
        projection = ", ".join(quote_identifier(name) for name in output_columns)
        con.execute(
            "COPY (SELECT "
            + projection
            + " FROM user_day) TO "
            + quote_sql(features_dir / f"{modality}.parquet")
            + " (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    return {
        "rows": con.execute("SELECT COUNT(*) FROM user_day").fetchone()[0],
        "columns": user_day_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_columns,
        "modality_features": modality_columns,
    }


def create_temporal_splits(
    con: duckdb.DuckDBPyConnection,
    splits_dir: Path,
) -> dict[str, Any]:
    dates = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT event_date FROM user_day ORDER BY event_date"
        ).fetchall()
    ]
    if len(dates) < 10:
        raise RuntimeError(
            f"Only {len(dates)} distinct user-day dates; at least 10 are "
            "required for a meaningful chronological split."
        )

    train_index = max(1, math.floor(len(dates) * 0.70))
    validation_index = max(train_index + 1, math.floor(len(dates) * 0.85))
    validation_index = min(validation_index, len(dates) - 1)
    train_end = dates[train_index - 1]
    validation_end = dates[validation_index - 1]
    test_start = dates[validation_index]

    con.execute(
        """
        CREATE TEMP TABLE user_day_with_split AS
        SELECT
            *,
            CASE
                WHEN event_date <= DATE """
        + quote_sql(train_end)
        + """
                THEN 'train'
                WHEN event_date <= DATE """
        + quote_sql(validation_end)
        + """
                THEN 'validation'
                ELSE 'test'
            END AS split
        FROM user_day
        """
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    con.execute(
        "COPY user_day_with_split TO "
        + quote_sql(splits_dir / "user_day_with_split.parquet")
        + " (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    for split_name in ("train", "validation", "test"):
        con.execute(
            "COPY (SELECT * FROM user_day_with_split WHERE split = "
            + quote_sql(split_name)
            + ") TO "
            + quote_sql(splits_dir / f"{split_name}.parquet")
            + " (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    split_rows = con.execute(
        """
        SELECT
            split,
            COUNT(*) AS rows,
            MIN(event_date) AS min_date,
            MAX(event_date) AS max_date,
            SUM(incident_label) AS incident_positive_user_days,
            SUM(observable_label) AS observable_positive_user_days,
            AVG(incident_label) AS incident_prevalence,
            AVG(observable_label) AS observable_prevalence
        FROM user_day_with_split
        GROUP BY split
        ORDER BY CASE split
            WHEN 'train' THEN 1
            WHEN 'validation' THEN 2
            ELSE 3
        END
        """
    ).fetchall()

    boundary_crossings = con.execute(
        """
        SELECT
            COUNT_IF(
                CAST(start_ts AS DATE) <= DATE """
        + quote_sql(train_end)
        + """ AND CAST(end_ts AS DATE) > DATE """
        + quote_sql(train_end)
        + """) AS train_boundary,
            COUNT_IF(
                CAST(start_ts AS DATE) <= DATE """
        + quote_sql(validation_end)
        + """ AND CAST(end_ts AS DATE) > DATE """
        + quote_sql(validation_end)
        + """) AS validation_boundary
        FROM incident_intervals
        """
    ).fetchone()

    report = {
        "strategy": "global_chronological_by_unique_calendar_date",
        "analysis_unit": "user × calendar day",
        "nominal_ratios": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "number_of_unique_dates": len(dates),
        "train_end": str(train_end),
        "validation_end": str(validation_end),
        "test_start": str(test_start),
        "incident_intervals_crossing_boundaries": {
            "train_validation_boundary": boundary_crossings[0] or 0,
            "validation_test_boundary": boundary_crossings[1] or 0,
        },
        "splits": [
            {
                "split": row[0],
                "rows": row[1],
                "min_date": str(row[2]),
                "max_date": str(row[3]),
                "incident_positive_user_days": row[4],
                "observable_positive_user_days": row[5],
                "incident_prevalence": row[6],
                "observable_prevalence": row[7],
            }
            for row in split_rows
        ],
        "warning": (
            "Chronological ordering is preserved, but a long CERT incident "
            "interval can cross a date boundary. The number of such intervals "
            "is reported above; do not interpret this split as incident-group "
            "independent. Use incident-aware sensitivity analysis when "
            "interpreting incident_label."
        ),
    }
    write_json(splits_dir / "temporal_split.json", report)
    return report


def prepare_dataset(
    events_dir: Path = DEFAULT_EVENTS_DIR,
    observable_file: Path = DEFAULT_OBSERVABLE_FILE,
    intervals_file: Path = DEFAULT_INTERVALS_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    overwrite: bool = False,
    memory_limit: str = "8GB",
    threads: int = 4,
    expected_observables: int | None = 7_323,
    expected_incidents: int | None = 70,
    export_events: bool = False,
) -> dict[str, Any]:
    """Build validated CERT r4.2 user-day features and temporal partitions."""
    events_dir = Path(events_dir).resolve()
    observable_file = Path(observable_file).resolve()
    intervals_file = Path(intervals_file).resolve()
    output_dir = Path(output_dir).resolve()

    for path in (observable_file, intervals_file):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file does not exist: {path}")

    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_dir}. Inspect it or pass --overwrite."
        )

    staging_dir = output_dir.with_name(output_dir.name + ".building")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    reports_dir = staging_dir / "reports"
    features_dir = staging_dir / "features"
    splits_dir = staging_dir / "splits"
    temp_dir = staging_dir / "duckdb_temp"
    for directory in (reports_dir, features_dir, splits_dir, temp_dir):
        directory.mkdir(parents=True, exist_ok=True)

    files = parquet_files(events_dir)
    log(f"Project root: {ROOT}")
    log(f"Input events: {events_dir}")
    log(f"Observable mapping: {observable_file}")
    log(f"Incident intervals: {intervals_file}")
    log(f"Parquet fragments: {len(files)}")
    log(f"Output staging directory: {staging_dir}")

    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET memory_limit = {quote_sql(memory_limit)}")
        con.execute(f"SET threads = {int(threads)}")
        con.execute("SET preserve_insertion_order = false")
        con.execute("SET temp_directory = " + quote_sql(temp_dir))

        log("Registering event Parquet...")
        con.execute(
            "CREATE VIEW events_raw AS SELECT * FROM read_parquet("
            + parquet_list_sql(files)
            + ", union_by_name = true)"
        )
        event_columns = set(get_columns(con, "events_raw"))
        required_event_columns = {
            "timestamp",
            "source",
            "event_id",
            "event_user",
            "pc",
        }
        missing_event_columns = required_event_columns - event_columns
        if missing_event_columns:
            raise RuntimeError(
                f"Input Parquet is missing columns: {sorted(missing_event_columns)}"
            )
        total_events = con.execute("SELECT COUNT(*) FROM events_raw").fetchone()[0]
        if total_events == 0:
            raise RuntimeError("The event Parquet dataset is empty.")
        log(f"Input events: {total_events:,}")

        log("Loading observable mapping...")
        con.execute(
            "CREATE TEMP TABLE observable_raw AS SELECT * FROM read_csv_auto("
            + quote_sql(observable_file)
            + ", header = true, all_varchar = true, sample_size = -1)"
        )
        observable_raw_columns = set(get_columns(con, "observable_raw"))
        required_observable_columns = {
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
        missing_observable_columns = (
            required_observable_columns - observable_raw_columns
        )
        if missing_observable_columns:
            raise RuntimeError(
                "observable_matching.csv is missing columns: "
                f"{sorted(missing_observable_columns)}"
            )

        false_mapping_rows = con.execute(
            """
            SELECT COUNT(*) FROM observable_raw
            WHERE lower(trim(CAST(matched AS VARCHAR))) <> 'true'
            """
        ).fetchone()[0]
        if false_mapping_rows:
            raise RuntimeError(
                f"Observable mapping contains {false_mapping_rows:,} rows "
                "with matched != True."
            )

        observable_id = normalize_id_sql("event_id")
        con.execute(
            """
            CREATE TEMP TABLE observable AS
            SELECT
                lower(trim(CAST(source AS VARCHAR))) AS source_key,
                """
            + observable_id
            + """
                AS event_id_key,
                try_cast(scenario AS INTEGER) AS observable_scenario,
                trim(CAST(incident_user AS VARCHAR)) AS observable_incident_user,
                trim(CAST(detail_file AS VARCHAR)) AS observable_detail_file,
                try_cast(detail_line AS BIGINT) AS observable_detail_line,
                trim(CAST(detail_user AS VARCHAR)) AS observable_detail_user,
                lower(trim(CAST(source_user AS VARCHAR))) AS source_user_key,
                trim(CAST(source_pc AS VARCHAR)) AS source_pc_value,
                try_strptime(
                    trim(CAST(source_timestamp AS VARCHAR)),
                    '%m/%d/%Y %H:%M:%S'
                ) AS source_timestamp_value
            FROM observable_raw
            """
        )

        observable_count = con.execute("SELECT COUNT(*) FROM observable").fetchone()[0]
        observable_key_count = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT source_key, event_id_key
                FROM observable
                GROUP BY source_key, event_id_key
            )
            """
        ).fetchone()[0]
        incident_count = con.execute(
            "SELECT COUNT(DISTINCT observable_detail_file) FROM observable"
        ).fetchone()[0]
        source_timestamp_parse_errors = con.execute(
            "SELECT COUNT(*) FROM observable WHERE source_timestamp_value IS NULL"
        ).fetchone()[0]
        if observable_count == 0:
            raise RuntimeError("No observable records were found.")
        if observable_key_count != observable_count:
            raise RuntimeError(
                "Observable mapping contains duplicate composite keys "
                "(source, normalized event_id)."
            )
        if (
            expected_observables is not None
            and observable_count != expected_observables
        ):
            raise RuntimeError(
                f"Expected {expected_observables:,} observable records for this "
                f"CERT release, found {observable_count:,}."
            )
        if expected_incidents is not None and incident_count != expected_incidents:
            raise RuntimeError(
                f"Expected {expected_incidents} incident detail files, "
                f"found {incident_count}."
            )

        log("Loading and validating incident intervals...")
        con.execute(
            """
            CREATE TEMP TABLE incident_intervals AS
            SELECT
                lower(trim(CAST(user AS VARCHAR))) AS user_key,
                try_strptime(trim(CAST("start" AS VARCHAR)), '%m/%d/%Y %H:%M:%S')
                    AS start_ts,
                try_strptime(trim(CAST("end" AS VARCHAR)), '%m/%d/%Y %H:%M:%S')
                    AS end_ts,
                try_cast(scenario AS INTEGER) AS scenario
            FROM read_csv_auto(
                """
            + quote_sql(intervals_file)
            + """,
                header = true,
                all_varchar = true,
                sample_size = -1
            )
            """
        )
        interval_count = con.execute(
            "SELECT COUNT(*) FROM incident_intervals"
        ).fetchone()[0]
        if expected_incidents is not None and interval_count != expected_incidents:
            raise RuntimeError(
                f"Expected {expected_incidents} incident intervals, "
                f"found {interval_count}."
            )
        invalid_intervals = con.execute(
            """
            SELECT COUNT(*) FROM incident_intervals
            WHERE user_key = '' OR start_ts IS NULL OR end_ts IS NULL
               OR end_ts < start_ts
            """
        ).fetchone()[0]
        if interval_count == 0 or invalid_intervals:
            raise RuntimeError(
                f"Incident interval validation failed: {invalid_intervals} "
                f"invalid rows among {interval_count}."
            )
        overlapping_intervals = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT
                    user_key,
                    start_ts,
                    lag(end_ts) OVER (
                        PARTITION BY user_key ORDER BY start_ts
                    ) AS previous_end
                FROM incident_intervals
            )
            WHERE start_ts <= previous_end
            """
        ).fetchone()[0]
        if overlapping_intervals:
            raise RuntimeError(
                f"Found {overlapping_intervals} overlapping incident intervals "
                "for the same user; interval labels would be ambiguous."
            )

        log("Normalizing composite event keys...")
        event_id = normalize_id_sql("e.event_id")
        con.execute(
            """
            CREATE VIEW events_normalized AS
            SELECT
                e.*,
                lower(trim(CAST(e.source AS VARCHAR))) AS __source_key,
                """
            + event_id
            + """ AS __event_id_key
            FROM events_raw AS e
            """
        )

        log("Validating observable-to-Parquet matches...")
        con.execute(
            """
            CREATE TEMP TABLE matched_by_key AS
            SELECT
                o.source_key,
                o.event_id_key,
                COUNT(*) AS event_rows,
                COUNT_IF(
                    o.source_user_key
                    <> lower(trim(CAST(e.event_user AS VARCHAR)))
                ) AS source_user_mismatches,
                COUNT_IF(
                    o.source_pc_value
                    <> trim(CAST(e.pc AS VARCHAR))
                ) AS source_pc_mismatches,
                COUNT_IF(
                    o.source_timestamp_value IS NOT NULL
                    AND o.source_timestamp_value <> CAST(e.timestamp AS TIMESTAMP)
                ) AS source_timestamp_mismatches
            FROM observable AS o
            INNER JOIN events_normalized AS e
                ON e.__source_key = o.source_key
               AND e.__event_id_key = o.event_id_key
            GROUP BY o.source_key, o.event_id_key
            """
        )
        matching_summary_row = con.execute(
            """
            SELECT
                COUNT(*) AS matched_keys,
                COALESCE(SUM(event_rows), 0) AS matched_event_rows,
                COUNT_IF(event_rows <> 1) AS duplicate_event_keys,
                COALESCE(SUM(source_user_mismatches), 0) AS user_mismatches,
                COALESCE(SUM(source_pc_mismatches), 0) AS pc_mismatches,
                COALESCE(SUM(source_timestamp_mismatches), 0) AS timestamp_mismatches
            FROM matched_by_key
            """
        ).fetchone()
        (
            matched_keys,
            matched_rows,
            duplicate_keys,
            user_mismatches,
            pc_mismatches,
            timestamp_mismatches,
        ) = matching_summary_row
        missing_keys = observable_count - matched_keys
        matching_report = {
            "observable_records": observable_count,
            "unique_composite_keys": observable_key_count,
            "matched_composite_keys": matched_keys,
            "matched_event_rows": matched_rows,
            "missing_composite_keys": missing_keys,
            "composite_keys_with_duplicate_source_rows": duplicate_keys,
            "source_user_mismatches": user_mismatches,
            "source_pc_mismatches": pc_mismatches,
            "source_timestamp_mismatches": timestamp_mismatches,
            "source_timestamp_parse_errors": source_timestamp_parse_errors,
            "incident_detail_files": incident_count,
            "incident_intervals": interval_count,
            "normalization": (
                "lower(trim(event_id)); remove one surrounding brace pair; "
                "match on (lower(source), normalized_event_id)"
            ),
        }
        write_json(reports_dir / "matching_validation.json", matching_report)

        if (
            missing_keys
            or duplicate_keys
            or user_mismatches
            or pc_mismatches
            or timestamp_mismatches
            or source_timestamp_parse_errors
        ):
            con.execute(
                """
                COPY (
                    SELECT
                        o.source_key AS source,
                        o.event_id_key AS normalized_event_id,
                        CASE
                            WHEN m.event_id_key IS NULL THEN 'missing'
                            WHEN m.event_rows <> 1 THEN 'duplicate_source_rows'
                            WHEN m.source_user_mismatches > 0
                                THEN 'source_user_mismatch'
                            WHEN m.source_pc_mismatches > 0 THEN 'source_pc_mismatch'
                            WHEN o.source_timestamp_value IS NULL
                                THEN 'source_timestamp_parse_error'
                            WHEN m.source_timestamp_mismatches > 0
                                THEN 'source_timestamp_mismatch'
                            ELSE 'unknown'
                        END AS exception
                    FROM observable o
                    LEFT JOIN matched_by_key m
                      ON m.source_key = o.source_key
                     AND m.event_id_key = o.event_id_key
                    WHERE m.event_id_key IS NULL
                       OR m.event_rows <> 1
                       OR m.source_user_mismatches > 0
                       OR m.source_pc_mismatches > 0
                       OR m.source_timestamp_mismatches > 0
                       OR o.source_timestamp_value IS NULL
                ) TO """
                + quote_sql(reports_dir / "matching_exceptions.csv")
                + " (HEADER, DELIMITER ',')"
            )
            raise RuntimeError(
                "Observable validation failed. See "
                "model_ready.building/reports/matching_validation.json "
                "and matching_exceptions.csv."
            )

        log(
            f"Validated {matched_keys:,}/{observable_count:,} observable keys; "
            "no missing, duplicate or metadata-mismatched events."
        )

        log("Creating corrected event view with independent labels...")
        normalized_columns = get_columns(con, "events_normalized")
        replaced_columns = {
            "incident_label",
            "observable_label",
            "scenario",
            "incident_user",
            "observable_detail_file",
            "observable_detail_line",
            "observable_detail_user",
            "event_user_differs_from_incident_user",
            "__source_key",
            "__event_id_key",
        }
        base_columns = [
            name for name in normalized_columns if name not in replaced_columns
        ]
        base_projection = ", ".join(
            f"e.{quote_identifier(name)}" for name in base_columns
        )
        con.execute(
            """
            CREATE VIEW corrected_events AS
            SELECT
                """
            + base_projection
            + """,
                CASE WHEN EXISTS (
                    SELECT 1
                    FROM incident_intervals i
                    WHERE i.user_key =
                        lower(trim(CAST(e.event_user AS VARCHAR)))
                      AND CAST(e.timestamp AS TIMESTAMP)
                          BETWEEN i.start_ts AND i.end_ts
                ) THEN 1 ELSE 0 END::TINYINT AS incident_label,
                CASE WHEN o.event_id_key IS NOT NULL
                    THEN 1 ELSE 0 END::TINYINT AS observable_label,
                o.observable_scenario,
                o.observable_incident_user,
                o.observable_detail_file,
                o.observable_detail_line,
                o.observable_detail_user,
                CASE
                    WHEN o.event_id_key IS NOT NULL
                     AND lower(trim(CAST(e.event_user AS VARCHAR)))
                         <> lower(trim(o.observable_incident_user))
                    THEN 1 ELSE 0
                END::TINYINT AS event_user_differs_from_incident_user
            FROM events_normalized e
            LEFT JOIN observable o
              ON o.source_key = e.__source_key
             AND o.event_id_key = e.__event_id_key
            """
        )

        label_counts = con.execute(
            """
            SELECT
                COUNT(*) AS events,
                SUM(incident_label) AS incident_interval_events,
                SUM(observable_label) AS observable_events,
                SUM(event_user_differs_from_incident_user)
                    AS observable_events_under_other_accounts
            FROM corrected_events
            """
        ).fetchone()
        if label_counts[0] != total_events:
            raise RuntimeError(
                "Corrected event view changed the number of source events."
            )
        if label_counts[2] != observable_count:
            raise RuntimeError(
                "Corrected observable labels do not equal validated mapping count."
            )

        if export_events:
            log("Exporting corrected event Parquet (this duplicates the event data)...")
            event_output = staging_dir / "events_corrected"
            event_output.mkdir(parents=True, exist_ok=True)
            con.execute(
                "COPY corrected_events TO "
                + quote_sql(event_output)
                + " (FORMAT PARQUET, PARTITION_BY (source), COMPRESSION ZSTD)"
            )

        log("Building user-day and modality features...")
        feature_report = create_user_day_features(con, features_dir)
        user_day_count = feature_report["rows"]
        log(f"User-day rows: {user_day_count:,}")

        log("Creating chronological train/validation/test partitions...")
        split_report = create_temporal_splits(con, splits_dir)

        source_counts = con.execute(
            """
            SELECT lower(CAST(source AS VARCHAR)) AS source, COUNT(*) AS rows
            FROM events_raw
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchall()
        report = {
            "dataset": "CERT r4.2",
            "input_events_dir": str(events_dir),
            "observable_mapping": str(observable_file),
            "incident_intervals": str(intervals_file),
            "input_parquet_fragments": len(files),
            "counts": {
                "source_events": total_events,
                "observable_records": observable_count,
                "observable_unique_keys": observable_key_count,
                "matched_observable_keys": matched_keys,
                "incident_detail_files": incident_count,
                "incident_intervals": interval_count,
                "incident_interval_events": label_counts[1],
                "observable_events": label_counts[2],
                "observable_events_under_other_accounts": label_counts[3],
                "user_day_rows": user_day_count,
            },
            "source_counts": {row[0]: row[1] for row in source_counts},
            "analysis_unit": "user × calendar day",
            "feature_columns": feature_report,
            "labels": {
                "incident_label": (
                    "Coarse event_user × incident-interval overlap. "
                    "Not an event-level maliciousness assertion."
                ),
                "observable_label": (
                    "Exact source + normalized event_id match to detailed "
                    "CERT observable records."
                ),
            },
            "temporal_split": split_report,
            "limitations": [
                (
                    "Only event-observed user-days are included; no dense "
                    "user-day panel is created."
                ),
                (
                    "Unlabelled user-days are not guaranteed normal because "
                    "CERT ground truth may be incomplete."
                ),
                (
                    "Observable events under alternate accounts are retained "
                    "and assigned to the event_user's user-day."
                ),
                (
                    "Global chronological splitting can place portions of one "
                    "long incident in different partitions; see temporal_split.json."
                ),
                (
                    "Psychometric attributes are excluded from the primary "
                    "operational feature set."
                ),
                (
                    "All encoders, imputers, scalers, feature selection and "
                    "thresholds must be fitted without using the test partition."
                ),
            ],
        }
        write_json(reports_dir / "preparation_report.json", report)

        write_json(
            staging_dir / "manifest.json",
            {
                "dataset": "CERT r4.2",
                "analysis_unit": "user × calendar day",
                "source_events": total_events,
                "user_day_rows": user_day_count,
                "exported_corrected_events": export_events,
                "outputs": [
                    "features/user_day.parquet",
                    "features/logon.parquet",
                    "features/device.parquet",
                    "features/http.parquet",
                    "features/email.parquet",
                    "features/file.parquet",
                    "features/feature_columns.json",
                    "splits/user_day_with_split.parquet",
                    "splits/train.parquet",
                    "splits/validation.parquet",
                    "splits/test.parquet",
                    "splits/temporal_split.json",
                    "reports/matching_validation.json",
                    "reports/preparation_report.json",
                ],
            },
        )
        write_json(reports_dir / "matching_validation.json", matching_report)

    finally:
        con.close()

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output appeared during preparation: {output_dir}")
        shutil.rmtree(output_dir)
    staging_dir.rename(output_dir)

    log("Preparation completed successfully.")
    log(f"Final output: {output_dir}")
    log(f"User-day rows: {user_day_count:,}")
    log(
        "Labels: "
        f"incident_interval={label_counts[1]:,}, "
        f"observable={label_counts[2]:,}, "
        f"alternate_account_observable={label_counts[3]:,}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare CERT r4.2 user-day features for classical anomaly detection."
        ),
    )
    parser.add_argument("--events-dir", type=Path, default=DEFAULT_EVENTS_DIR)
    parser.add_argument("--observable-file", type=Path, default=DEFAULT_OBSERVABLE_FILE)
    parser.add_argument("--intervals-file", type=Path, default=DEFAULT_INTERVALS_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--expected-observables", type=int, default=7_323)
    parser.add_argument("--expected-incidents", type=int, default=70)
    parser.add_argument("--skip-release-count-checks", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--export-events",
        action="store_true",
        help=(
            "Also export all corrected events; this duplicates the large event dataset."
        ),
    )
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    prepare_dataset(
        events_dir=args.events_dir,
        observable_file=args.observable_file,
        intervals_file=args.intervals_file,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        memory_limit=args.memory_limit,
        threads=args.threads,
        expected_observables=(
            None if args.skip_release_count_checks else args.expected_observables
        ),
        expected_incidents=(
            None if args.skip_release_count_checks else args.expected_incidents
        ),
        export_events=args.export_events,
    )


if __name__ == "__main__":
    main()
,
                        1
                    )
                END)::BIGINT AS file_unique_extensions
                """,
                """
                COUNT(DISTINCT CASE
                    WHEN lower(CAST(source AS VARCHAR)) = 'file'
                    THEN lower(trim(CAST(filename AS VARCHAR)))
                END)::BIGINT AS file_unique_names
                """,
            ]
        )

    categorical_columns = [name for name in LDAP_CATEGORICAL_COLUMNS if name in columns]
    for name in categorical_columns:
        expressions.append(
            f"arg_max({quote_identifier(name)}, timestamp) AS {quote_identifier(name)}"
        )

    if "ldap_snapshot_date" in columns:
        expressions.append("MAX(ldap_snapshot_date) AS ldap_snapshot_date")

    con.execute(
        """
        CREATE TEMP TABLE user_day AS
        SELECT
            CAST(event_user AS VARCHAR) AS user_id,
            CAST(timestamp AS DATE) AS event_date,
        """
        + ",\n".join(expressions)
        + """
        FROM corrected_events
        WHERE event_user IS NOT NULL
          AND trim(CAST(event_user AS VARCHAR)) <> ''
          AND timestamp IS NOT NULL
        GROUP BY
            CAST(event_user AS VARCHAR),
            CAST(timestamp AS DATE)
        """
    )

    features_dir.mkdir(parents=True, exist_ok=True)
    con.execute(
        "COPY user_day TO "
        + quote_sql(features_dir / "user_day.parquet")
        + " (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    user_day_columns = get_columns(con, "user_day")
    target_and_metadata = {
        "user_id",
        "event_date",
        "incident_label",
        "observable_label",
        "observable_scenarios",
        "incident_interval_events",
        "observable_events",
    }
    numeric_features = [
        name
        for name in user_day_columns
        if name not in target_and_metadata
        and name not in categorical_columns
        and name != "ldap_snapshot_date"
    ]
    feature_metadata = {
        "dataset": "CERT r4.2",
        "analysis_unit": "user × calendar day",
        "numeric_features": numeric_features,
        "categorical_features": categorical_columns,
        "target_columns": [
            "incident_label",
            "observable_label",
            "incident_interval_events",
            "observable_events",
            "observable_scenarios",
        ],
        "identifier_columns": ["user_id", "event_date"],
        "excluded_from_model_inputs": [
            "user_id",
            "event_date",
            "incident_label",
            "observable_label",
            "incident_interval_events",
            "observable_events",
            "observable_scenarios",
            "scenario",
            "incident_user",
            "observable_incident_user",
            "observable_detail_file",
            "observable_detail_line",
            "observable_detail_user",
            "event_user_differs_from_incident_user",
            "event_id",
            "ldap_snapshot_date",
        ],
        "label_semantics": {
            "incident_label": (
                "1 if at least one event for this event_user occurred inside "
                "that user's CERT incident interval; coarse context, not proof "
                "that every event is malicious."
            ),
            "observable_label": (
                "1 if at least one event in this user-day is explicitly listed "
                "in the detailed CERT observable records."
            ),
        },
        "notes": [
            "Only user-days with at least one recorded event are included.",
            "Unlabelled user-days are not asserted to be normal.",
            "Observable events performed under another account are assigned to "
            "the event_user's user-day and remain observable positives.",
            "LDAP attributes come from the event-level backward as-of join.",
            "Psychometric attributes are deliberately excluded from the primary "
            "operational feature set.",
            "Fit imputers, encoders, scalers, feature selection and thresholds "
            "on train/validation only, never on test.",
        ],
    }
    write_json(features_dir / "feature_columns.json", feature_metadata)

    modality_columns = {
        "logon": [
            "logon_events",
            "logon_after_hours_events",
            "logon_login_count",
            "logon_logoff_count",
        ],
        "device": [
            "device_events",
            "device_after_hours_events",
            "device_connect_count",
            "device_disconnect_count",
        ],
        "http": [
            "http_events",
            "http_after_hours_events",
            "http_unique_hosts",
            "http_unique_urls",
            "http_https_events",
        ],
        "email": [
            "email_events",
            "email_after_hours_events",
            "email_mean_size",
            "email_max_size",
            "email_total_size",
            "email_attachments_sum",
        ],
        "file": [
            "file_events",
            "file_after_hours_events",
            "file_unique_extensions",
            "file_unique_names",
        ],
    }
    available = set(user_day_columns)
    for modality, requested in modality_columns.items():
        selected = [name for name in requested if name in available]
        output_columns = [
            "user_id",
            "event_date",
            *selected,
            "incident_label",
            "observable_label",
            "incident_interval_events",
            "observable_events",
            "observable_scenarios",
        ]
        projection = ", ".join(quote_identifier(name) for name in output_columns)
        con.execute(
            "COPY (SELECT "
            + projection
            + " FROM user_day) TO "
            + quote_sql(features_dir / f"{modality}.parquet")
            + " (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    return {
        "rows": con.execute("SELECT COUNT(*) FROM user_day").fetchone()[0],
        "columns": user_day_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_columns,
        "modality_features": modality_columns,
    }


def create_temporal_splits(
    con: duckdb.DuckDBPyConnection,
    splits_dir: Path,
) -> dict[str, Any]:
    dates = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT event_date FROM user_day ORDER BY event_date"
        ).fetchall()
    ]
    if len(dates) < 10:
        raise RuntimeError(
            f"Only {len(dates)} distinct user-day dates; at least 10 are "
            "required for a meaningful chronological split."
        )

    train_index = max(1, math.floor(len(dates) * 0.70))
    validation_index = max(train_index + 1, math.floor(len(dates) * 0.85))
    validation_index = min(validation_index, len(dates) - 1)
    train_end = dates[train_index - 1]
    validation_end = dates[validation_index - 1]
    test_start = dates[validation_index]

    con.execute(
        """
        CREATE TEMP TABLE user_day_with_split AS
        SELECT
            *,
            CASE
                WHEN event_date <= DATE """
        + quote_sql(train_end)
        + """
                THEN 'train'
                WHEN event_date <= DATE """
        + quote_sql(validation_end)
        + """
                THEN 'validation'
                ELSE 'test'
            END AS split
        FROM user_day
        """
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    con.execute(
        "COPY user_day_with_split TO "
        + quote_sql(splits_dir / "user_day_with_split.parquet")
        + " (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    for split_name in ("train", "validation", "test"):
        con.execute(
            "COPY (SELECT * FROM user_day_with_split WHERE split = "
            + quote_sql(split_name)
            + ") TO "
            + quote_sql(splits_dir / f"{split_name}.parquet")
            + " (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    split_rows = con.execute(
        """
        SELECT
            split,
            COUNT(*) AS rows,
            MIN(event_date) AS min_date,
            MAX(event_date) AS max_date,
            SUM(incident_label) AS incident_positive_user_days,
            SUM(observable_label) AS observable_positive_user_days,
            AVG(incident_label) AS incident_prevalence,
            AVG(observable_label) AS observable_prevalence
        FROM user_day_with_split
        GROUP BY split
        ORDER BY CASE split
            WHEN 'train' THEN 1
            WHEN 'validation' THEN 2
            ELSE 3
        END
        """
    ).fetchall()

    boundary_crossings = con.execute(
        """
        SELECT
            COUNT_IF(
                CAST(start_ts AS DATE) <= DATE """
        + quote_sql(train_end)
        + """ AND CAST(end_ts AS DATE) > DATE """
        + quote_sql(train_end)
        + """) AS train_boundary,
            COUNT_IF(
                CAST(start_ts AS DATE) <= DATE """
        + quote_sql(validation_end)
        + """ AND CAST(end_ts AS DATE) > DATE """
        + quote_sql(validation_end)
        + """) AS validation_boundary
        FROM incident_intervals
        """
    ).fetchone()

    report = {
        "strategy": "global_chronological_by_unique_calendar_date",
        "analysis_unit": "user × calendar day",
        "nominal_ratios": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "number_of_unique_dates": len(dates),
        "train_end": str(train_end),
        "validation_end": str(validation_end),
        "test_start": str(test_start),
        "incident_intervals_crossing_boundaries": {
            "train_validation_boundary": boundary_crossings[0] or 0,
            "validation_test_boundary": boundary_crossings[1] or 0,
        },
        "splits": [
            {
                "split": row[0],
                "rows": row[1],
                "min_date": str(row[2]),
                "max_date": str(row[3]),
                "incident_positive_user_days": row[4],
                "observable_positive_user_days": row[5],
                "incident_prevalence": row[6],
                "observable_prevalence": row[7],
            }
            for row in split_rows
        ],
        "warning": (
            "Chronological ordering is preserved, but a long CERT incident "
            "interval can cross a date boundary. The number of such intervals "
            "is reported above; do not interpret this split as incident-group "
            "independent. Use incident-aware sensitivity analysis when "
            "interpreting incident_label."
        ),
    }
    write_json(splits_dir / "temporal_split.json", report)
    return report


def prepare_dataset(
    events_dir: Path = DEFAULT_EVENTS_DIR,
    observable_file: Path = DEFAULT_OBSERVABLE_FILE,
    intervals_file: Path = DEFAULT_INTERVALS_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    overwrite: bool = False,
    memory_limit: str = "8GB",
    threads: int = 4,
    expected_observables: int | None = 7_323,
    expected_incidents: int | None = 70,
    export_events: bool = False,
) -> dict[str, Any]:
    """Build validated CERT r4.2 user-day features and temporal partitions."""
    events_dir = Path(events_dir).resolve()
    observable_file = Path(observable_file).resolve()
    intervals_file = Path(intervals_file).resolve()
    output_dir = Path(output_dir).resolve()

    for path in (observable_file, intervals_file):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file does not exist: {path}")

    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_dir}. Inspect it or pass --overwrite."
        )

    staging_dir = output_dir.with_name(output_dir.name + ".building")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    reports_dir = staging_dir / "reports"
    features_dir = staging_dir / "features"
    splits_dir = staging_dir / "splits"
    temp_dir = staging_dir / "duckdb_temp"
    for directory in (reports_dir, features_dir, splits_dir, temp_dir):
        directory.mkdir(parents=True, exist_ok=True)

    files = parquet_files(events_dir)
    log(f"Project root: {ROOT}")
    log(f"Input events: {events_dir}")
    log(f"Observable mapping: {observable_file}")
    log(f"Incident intervals: {intervals_file}")
    log(f"Parquet fragments: {len(files)}")
    log(f"Output staging directory: {staging_dir}")

    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET memory_limit = {quote_sql(memory_limit)}")
        con.execute(f"SET threads = {int(threads)}")
        con.execute("SET preserve_insertion_order = false")
        con.execute("SET temp_directory = " + quote_sql(temp_dir))

        log("Registering event Parquet...")
        con.execute(
            "CREATE VIEW events_raw AS SELECT * FROM read_parquet("
            + parquet_list_sql(files)
            + ", union_by_name = true)"
        )
        event_columns = set(get_columns(con, "events_raw"))
        required_event_columns = {
            "timestamp",
            "source",
            "event_id",
            "event_user",
            "pc",
        }
        missing_event_columns = required_event_columns - event_columns
        if missing_event_columns:
            raise RuntimeError(
                f"Input Parquet is missing columns: {sorted(missing_event_columns)}"
            )
        total_events = con.execute("SELECT COUNT(*) FROM events_raw").fetchone()[0]
        if total_events == 0:
            raise RuntimeError("The event Parquet dataset is empty.")
        log(f"Input events: {total_events:,}")

        log("Loading observable mapping...")
        con.execute(
            "CREATE TEMP TABLE observable_raw AS SELECT * FROM read_csv_auto("
            + quote_sql(observable_file)
            + ", header = true, all_varchar = true, sample_size = -1)"
        )
        observable_raw_columns = set(get_columns(con, "observable_raw"))
        required_observable_columns = {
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
        missing_observable_columns = (
            required_observable_columns - observable_raw_columns
        )
        if missing_observable_columns:
            raise RuntimeError(
                "observable_matching.csv is missing columns: "
                f"{sorted(missing_observable_columns)}"
            )

        false_mapping_rows = con.execute(
            """
            SELECT COUNT(*) FROM observable_raw
            WHERE lower(trim(CAST(matched AS VARCHAR))) <> 'true'
            """
        ).fetchone()[0]
        if false_mapping_rows:
            raise RuntimeError(
                f"Observable mapping contains {false_mapping_rows:,} rows "
                "with matched != True."
            )

        observable_id = normalize_id_sql("event_id")
        con.execute(
            """
            CREATE TEMP TABLE observable AS
            SELECT
                lower(trim(CAST(source AS VARCHAR))) AS source_key,
                """
            + observable_id
            + """
                AS event_id_key,
                try_cast(scenario AS INTEGER) AS observable_scenario,
                trim(CAST(incident_user AS VARCHAR)) AS observable_incident_user,
                trim(CAST(detail_file AS VARCHAR)) AS observable_detail_file,
                try_cast(detail_line AS BIGINT) AS observable_detail_line,
                trim(CAST(detail_user AS VARCHAR)) AS observable_detail_user,
                lower(trim(CAST(source_user AS VARCHAR))) AS source_user_key,
                trim(CAST(source_pc AS VARCHAR)) AS source_pc_value,
                try_strptime(
                    trim(CAST(source_timestamp AS VARCHAR)),
                    '%m/%d/%Y %H:%M:%S'
                ) AS source_timestamp_value
            FROM observable_raw
            """
        )

        observable_count = con.execute("SELECT COUNT(*) FROM observable").fetchone()[0]
        observable_key_count = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT source_key, event_id_key
                FROM observable
                GROUP BY source_key, event_id_key
            )
            """
        ).fetchone()[0]
        incident_count = con.execute(
            "SELECT COUNT(DISTINCT observable_detail_file) FROM observable"
        ).fetchone()[0]
        source_timestamp_parse_errors = con.execute(
            "SELECT COUNT(*) FROM observable WHERE source_timestamp_value IS NULL"
        ).fetchone()[0]
        if observable_count == 0:
            raise RuntimeError("No observable records were found.")
        if observable_key_count != observable_count:
            raise RuntimeError(
                "Observable mapping contains duplicate composite keys "
                "(source, normalized event_id)."
            )
        if (
            expected_observables is not None
            and observable_count != expected_observables
        ):
            raise RuntimeError(
                f"Expected {expected_observables:,} observable records for this "
                f"CERT release, found {observable_count:,}."
            )
        if expected_incidents is not None and incident_count != expected_incidents:
            raise RuntimeError(
                f"Expected {expected_incidents} incident detail files, "
                f"found {incident_count}."
            )

        log("Loading and validating incident intervals...")
        con.execute(
            """
            CREATE TEMP TABLE incident_intervals AS
            SELECT
                lower(trim(CAST(user AS VARCHAR))) AS user_key,
                try_strptime(trim(CAST("start" AS VARCHAR)), '%m/%d/%Y %H:%M:%S')
                    AS start_ts,
                try_strptime(trim(CAST("end" AS VARCHAR)), '%m/%d/%Y %H:%M:%S')
                    AS end_ts,
                try_cast(scenario AS INTEGER) AS scenario
            FROM read_csv_auto(
                """
            + quote_sql(intervals_file)
            + """,
                header = true,
                all_varchar = true,
                sample_size = -1
            )
            """
        )
        interval_count = con.execute(
            "SELECT COUNT(*) FROM incident_intervals"
        ).fetchone()[0]
        if expected_incidents is not None and interval_count != expected_incidents:
            raise RuntimeError(
                f"Expected {expected_incidents} incident intervals, "
                f"found {interval_count}."
            )
        invalid_intervals = con.execute(
            """
            SELECT COUNT(*) FROM incident_intervals
            WHERE user_key = '' OR start_ts IS NULL OR end_ts IS NULL
               OR end_ts < start_ts
            """
        ).fetchone()[0]
        if interval_count == 0 or invalid_intervals:
            raise RuntimeError(
                f"Incident interval validation failed: {invalid_intervals} "
                f"invalid rows among {interval_count}."
            )
        overlapping_intervals = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT
                    user_key,
                    start_ts,
                    lag(end_ts) OVER (
                        PARTITION BY user_key ORDER BY start_ts
                    ) AS previous_end
                FROM incident_intervals
            )
            WHERE start_ts <= previous_end
            """
        ).fetchone()[0]
        if overlapping_intervals:
            raise RuntimeError(
                f"Found {overlapping_intervals} overlapping incident intervals "
                "for the same user; interval labels would be ambiguous."
            )

        log("Normalizing composite event keys...")
        event_id = normalize_id_sql("e.event_id")
        con.execute(
            """
            CREATE VIEW events_normalized AS
            SELECT
                e.*,
                lower(trim(CAST(e.source AS VARCHAR))) AS __source_key,
                """
            + event_id
            + """ AS __event_id_key
            FROM events_raw AS e
            """
        )

        log("Validating observable-to-Parquet matches...")
        con.execute(
            """
            CREATE TEMP TABLE matched_by_key AS
            SELECT
                o.source_key,
                o.event_id_key,
                COUNT(*) AS event_rows,
                COUNT_IF(
                    o.source_user_key
                    <> lower(trim(CAST(e.event_user AS VARCHAR)))
                ) AS source_user_mismatches,
                COUNT_IF(
                    o.source_pc_value
                    <> trim(CAST(e.pc AS VARCHAR))
                ) AS source_pc_mismatches,
                COUNT_IF(
                    o.source_timestamp_value IS NOT NULL
                    AND o.source_timestamp_value <> CAST(e.timestamp AS TIMESTAMP)
                ) AS source_timestamp_mismatches
            FROM observable AS o
            INNER JOIN events_normalized AS e
                ON e.__source_key = o.source_key
               AND e.__event_id_key = o.event_id_key
            GROUP BY o.source_key, o.event_id_key
            """
        )
        matching_summary_row = con.execute(
            """
            SELECT
                COUNT(*) AS matched_keys,
                COALESCE(SUM(event_rows), 0) AS matched_event_rows,
                COUNT_IF(event_rows <> 1) AS duplicate_event_keys,
                COALESCE(SUM(source_user_mismatches), 0) AS user_mismatches,
                COALESCE(SUM(source_pc_mismatches), 0) AS pc_mismatches,
                COALESCE(SUM(source_timestamp_mismatches), 0) AS timestamp_mismatches
            FROM matched_by_key
            """
        ).fetchone()
        (
            matched_keys,
            matched_rows,
            duplicate_keys,
            user_mismatches,
            pc_mismatches,
            timestamp_mismatches,
        ) = matching_summary_row
        missing_keys = observable_count - matched_keys
        matching_report = {
            "observable_records": observable_count,
            "unique_composite_keys": observable_key_count,
            "matched_composite_keys": matched_keys,
            "matched_event_rows": matched_rows,
            "missing_composite_keys": missing_keys,
            "composite_keys_with_duplicate_source_rows": duplicate_keys,
            "source_user_mismatches": user_mismatches,
            "source_pc_mismatches": pc_mismatches,
            "source_timestamp_mismatches": timestamp_mismatches,
            "source_timestamp_parse_errors": source_timestamp_parse_errors,
            "incident_detail_files": incident_count,
            "incident_intervals": interval_count,
            "normalization": (
                "lower(trim(event_id)); remove one surrounding brace pair; "
                "match on (lower(source), normalized_event_id)"
            ),
        }
        write_json(reports_dir / "matching_validation.json", matching_report)

        if (
            missing_keys
            or duplicate_keys
            or user_mismatches
            or pc_mismatches
            or timestamp_mismatches
            or source_timestamp_parse_errors
        ):
            con.execute(
                """
                COPY (
                    SELECT
                        o.source_key AS source,
                        o.event_id_key AS normalized_event_id,
                        CASE
                            WHEN m.event_id_key IS NULL THEN 'missing'
                            WHEN m.event_rows <> 1 THEN 'duplicate_source_rows'
                            WHEN m.source_user_mismatches > 0
                                THEN 'source_user_mismatch'
                            WHEN m.source_pc_mismatches > 0 THEN 'source_pc_mismatch'
                            WHEN o.source_timestamp_value IS NULL
                                THEN 'source_timestamp_parse_error'
                            WHEN m.source_timestamp_mismatches > 0
                                THEN 'source_timestamp_mismatch'
                            ELSE 'unknown'
                        END AS exception
                    FROM observable o
                    LEFT JOIN matched_by_key m
                      ON m.source_key = o.source_key
                     AND m.event_id_key = o.event_id_key
                    WHERE m.event_id_key IS NULL
                       OR m.event_rows <> 1
                       OR m.source_user_mismatches > 0
                       OR m.source_pc_mismatches > 0
                       OR m.source_timestamp_mismatches > 0
                       OR o.source_timestamp_value IS NULL
                ) TO """
                + quote_sql(reports_dir / "matching_exceptions.csv")
                + " (HEADER, DELIMITER ',')"
            )
            raise RuntimeError(
                "Observable validation failed. See "
                "model_ready.building/reports/matching_validation.json "
                "and matching_exceptions.csv."
            )

        log(
            f"Validated {matched_keys:,}/{observable_count:,} observable keys; "
            "no missing, duplicate or metadata-mismatched events."
        )

        log("Creating corrected event view with independent labels...")
        normalized_columns = get_columns(con, "events_normalized")
        replaced_columns = {
            "incident_label",
            "observable_label",
            "scenario",
            "incident_user",
            "observable_detail_file",
            "observable_detail_line",
            "observable_detail_user",
            "event_user_differs_from_incident_user",
            "__source_key",
            "__event_id_key",
        }
        base_columns = [
            name for name in normalized_columns if name not in replaced_columns
        ]
        base_projection = ", ".join(
            f"e.{quote_identifier(name)}" for name in base_columns
        )
        con.execute(
            """
            CREATE VIEW corrected_events AS
            SELECT
                """
            + base_projection
            + """,
                CASE WHEN EXISTS (
                    SELECT 1
                    FROM incident_intervals i
                    WHERE i.user_key =
                        lower(trim(CAST(e.event_user AS VARCHAR)))
                      AND CAST(e.timestamp AS TIMESTAMP)
                          BETWEEN i.start_ts AND i.end_ts
                ) THEN 1 ELSE 0 END::TINYINT AS incident_label,
                CASE WHEN o.event_id_key IS NOT NULL
                    THEN 1 ELSE 0 END::TINYINT AS observable_label,
                o.observable_scenario,
                o.observable_incident_user,
                o.observable_detail_file,
                o.observable_detail_line,
                o.observable_detail_user,
                CASE
                    WHEN o.event_id_key IS NOT NULL
                     AND lower(trim(CAST(e.event_user AS VARCHAR)))
                         <> lower(trim(o.observable_incident_user))
                    THEN 1 ELSE 0
                END::TINYINT AS event_user_differs_from_incident_user
            FROM events_normalized e
            LEFT JOIN observable o
              ON o.source_key = e.__source_key
             AND o.event_id_key = e.__event_id_key
            """
        )

        label_counts = con.execute(
            """
            SELECT
                COUNT(*) AS events,
                SUM(incident_label) AS incident_interval_events,
                SUM(observable_label) AS observable_events,
                SUM(event_user_differs_from_incident_user)
                    AS observable_events_under_other_accounts
            FROM corrected_events
            """
        ).fetchone()
        if label_counts[0] != total_events:
            raise RuntimeError(
                "Corrected event view changed the number of source events."
            )
        if label_counts[2] != observable_count:
            raise RuntimeError(
                "Corrected observable labels do not equal validated mapping count."
            )

        if export_events:
            log("Exporting corrected event Parquet (this duplicates the event data)...")
            event_output = staging_dir / "events_corrected"
            event_output.mkdir(parents=True, exist_ok=True)
            con.execute(
                "COPY corrected_events TO "
                + quote_sql(event_output)
                + " (FORMAT PARQUET, PARTITION_BY (source), COMPRESSION ZSTD)"
            )

        log("Building user-day and modality features...")
        feature_report = create_user_day_features(con, features_dir)
        user_day_count = feature_report["rows"]
        log(f"User-day rows: {user_day_count:,}")

        log("Creating chronological train/validation/test partitions...")
        split_report = create_temporal_splits(con, splits_dir)

        source_counts = con.execute(
            """
            SELECT lower(CAST(source AS VARCHAR)) AS source, COUNT(*) AS rows
            FROM events_raw
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchall()
        report = {
            "dataset": "CERT r4.2",
            "input_events_dir": str(events_dir),
            "observable_mapping": str(observable_file),
            "incident_intervals": str(intervals_file),
            "input_parquet_fragments": len(files),
            "counts": {
                "source_events": total_events,
                "observable_records": observable_count,
                "observable_unique_keys": observable_key_count,
                "matched_observable_keys": matched_keys,
                "incident_detail_files": incident_count,
                "incident_intervals": interval_count,
                "incident_interval_events": label_counts[1],
                "observable_events": label_counts[2],
                "observable_events_under_other_accounts": label_counts[3],
                "user_day_rows": user_day_count,
            },
            "source_counts": {row[0]: row[1] for row in source_counts},
            "analysis_unit": "user × calendar day",
            "feature_columns": feature_report,
            "labels": {
                "incident_label": (
                    "Coarse event_user × incident-interval overlap. "
                    "Not an event-level maliciousness assertion."
                ),
                "observable_label": (
                    "Exact source + normalized event_id match to detailed "
                    "CERT observable records."
                ),
            },
            "temporal_split": split_report,
            "limitations": [
                (
                    "Only event-observed user-days are included; no dense "
                    "user-day panel is created."
                ),
                (
                    "Unlabelled user-days are not guaranteed normal because "
                    "CERT ground truth may be incomplete."
                ),
                (
                    "Observable events under alternate accounts are retained "
                    "and assigned to the event_user's user-day."
                ),
                (
                    "Global chronological splitting can place portions of one "
                    "long incident in different partitions; see temporal_split.json."
                ),
                (
                    "Psychometric attributes are excluded from the primary "
                    "operational feature set."
                ),
                (
                    "All encoders, imputers, scalers, feature selection and "
                    "thresholds must be fitted without using the test partition."
                ),
            ],
        }
        write_json(reports_dir / "preparation_report.json", report)

        write_json(
            staging_dir / "manifest.json",
            {
                "dataset": "CERT r4.2",
                "analysis_unit": "user × calendar day",
                "source_events": total_events,
                "user_day_rows": user_day_count,
                "exported_corrected_events": export_events,
                "outputs": [
                    "features/user_day.parquet",
                    "features/logon.parquet",
                    "features/device.parquet",
                    "features/http.parquet",
                    "features/email.parquet",
                    "features/file.parquet",
                    "features/feature_columns.json",
                    "splits/user_day_with_split.parquet",
                    "splits/train.parquet",
                    "splits/validation.parquet",
                    "splits/test.parquet",
                    "splits/temporal_split.json",
                    "reports/matching_validation.json",
                    "reports/preparation_report.json",
                ],
            },
        )
        write_json(reports_dir / "matching_validation.json", matching_report)

    finally:
        con.close()

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output appeared during preparation: {output_dir}")
        shutil.rmtree(output_dir)
    staging_dir.rename(output_dir)

    log("Preparation completed successfully.")
    log(f"Final output: {output_dir}")
    log(f"User-day rows: {user_day_count:,}")
    log(
        "Labels: "
        f"incident_interval={label_counts[1]:,}, "
        f"observable={label_counts[2]:,}, "
        f"alternate_account_observable={label_counts[3]:,}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare CERT r4.2 user-day features for classical anomaly detection."
        ),
    )
    parser.add_argument("--events-dir", type=Path, default=DEFAULT_EVENTS_DIR)
    parser.add_argument("--observable-file", type=Path, default=DEFAULT_OBSERVABLE_FILE)
    parser.add_argument("--intervals-file", type=Path, default=DEFAULT_INTERVALS_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--expected-observables", type=int, default=7_323)
    parser.add_argument("--expected-incidents", type=int, default=70)
    parser.add_argument("--skip-release-count-checks", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--export-events",
        action="store_true",
        help=(
            "Also export all corrected events; this duplicates the large event dataset."
        ),
    )
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    prepare_dataset(
        events_dir=args.events_dir,
        observable_file=args.observable_file,
        intervals_file=args.intervals_file,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        memory_limit=args.memory_limit,
        threads=args.threads,
        expected_observables=(
            None if args.skip_release_count_checks else args.expected_observables
        ),
        expected_incidents=(
            None if args.skip_release_count_checks else args.expected_incidents
        ),
        export_events=args.export_events,
    )


if __name__ == "__main__":
    main()
