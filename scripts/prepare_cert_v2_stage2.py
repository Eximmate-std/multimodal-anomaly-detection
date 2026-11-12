from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVENTS = ROOT / "data" / "processed" / "cert_r4.2" / "events"
DEFAULT_STAGE1 = ROOT / "data" / "processed" / "cert_r4.2" / "model_ready_v2"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "cert_r4.2" / "model_ready_v2_stage2"
WINDOWS = {"1h": "1 hour", "4h": "4 hours", "1d": "1 day"}
MODALITIES = ("logon", "device", "http", "email", "file")
HISTORY_FEATURES = (
    "total_events",
    "logon_events",
    "device_events",
    "http_events",
    "email_events",
    "file_events",
)


def quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def parquet_files(directory: Path) -> list[Path]:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files under {directory}")
    return files


def parquet_list(files: list[Path]) -> str:
    return "[" + ", ".join(quote(path) for path in files) + "]"


def feature_names() -> list[str]:
    names = [
        "total_events",
        "active_modalities",
        "distinct_pcs",
        "distinct_event_timestamps",
        "activity_span_seconds",
        "after_hours_events",
        "weekend_events",
        "events_per_window_hour",
        "mean_inter_event_seconds",
        "std_inter_event_seconds",
        "min_inter_event_seconds",
        "max_inter_event_seconds",
        "max_events_5m",
        "max_events_15m",
        "max_events_60m",
        "events_in_dense_15m",
        "new_pc_events",
        "new_activity_events",
        "device_to_file_transitions",
        "file_to_http_transitions",
        "device_to_http_transitions",
        "device_file_http_sequences",
        "cross_modal_transitions",
        "logon_login_events",
        "logon_logoff_events",
        "device_connect_events",
        "device_disconnect_events",
        "http_unique_urls",
        "email_mean_size",
        "email_max_size",
        "email_total_size",
        "email_attachments_sum",
        "file_unique_names",
    ]
    for modality in MODALITIES:
        names.extend(
            [
                f"{modality}_events",
                f"{modality}_after_hours_events",
                f"{modality}_new_pc_events",
                f"{modality}_new_activity_events",
            ]
        )
    names.extend(
        [
            "http_unique_hosts",
            "http_new_host_events",
            "file_unique_extensions",
            "file_new_extension_events",
            "email_unique_recipients",
            "email_new_recipient_events",
        ]
    )
    for name in HISTORY_FEATURES:
        names.extend(
            [
                f"history_{name}_mean_30",
                f"history_{name}_std_30",
                f"history_{name}_zscore",
                f"history_{name}_ratio",
            ]
        )
    names.extend(["history_windows_30", "history_days_since_last_active"])
    return names


def build_event_features(con: duckdb.DuckDBPyConnection, events_dir: Path) -> int:
    files = parquet_files(events_dir)
    con.execute(
        "CREATE VIEW raw_events AS SELECT * FROM read_parquet("
        + parquet_list(files)
        + ", union_by_name=true)"
    )
    columns = {
        row[0] for row in con.execute("DESCRIBE SELECT * FROM raw_events").fetchall()
    }
    required = {
        "timestamp",
        "source",
        "event_id",
        "event_user",
        "pc",
        "activity",
        "url",
        "filename",
        "to",
        "cc",
        "bcc",
    }
    missing = required - columns
    if missing:
        raise RuntimeError(f"Event Parquet is missing columns: {sorted(missing)}")

    # All novelty flags are based on first appearance in the observed past.
    # No target, incident, scenario or LDAP columns are read into this feature view.
    email_size_expression = (
        "try_cast(size AS DOUBLE)" if "size" in columns else "NULL::DOUBLE"
    )
    email_attachments_expression = (
        "try_cast(attachments AS DOUBLE)"
        if "attachments" in columns
        else "NULL::DOUBLE"
    )
    con.execute(
        f"""
        CREATE TEMP TABLE event_features AS
        WITH base AS (
            SELECT
                CAST(timestamp AS TIMESTAMP) AS event_ts,
                lower(trim(CAST(source AS VARCHAR))) AS source,
                CAST(event_user AS VARCHAR) AS user_id,
                nullif(trim(CAST(pc AS VARCHAR)), '') AS pc,
                lower(nullif(trim(CAST(activity AS VARCHAR)), '')) AS activity,
                lower(nullif(
                    regexp_extract(
                        trim(CAST(url AS VARCHAR)),
                        '^(?:https?://)?([^/:?#]+)', 1
                    ), ''
                )) AS host,
                lower(nullif(
                    regexp_extract(trim(CAST(filename AS VARCHAR)), '\\.([^.]+)$', 1),
                    ''
                )) AS extension,
                lower(nullif(trim(
                    coalesce(CAST("to" AS VARCHAR), '') || '|' ||
                    coalesce(CAST(cc AS VARCHAR), '') || '|' ||
                    coalesce(CAST(bcc AS VARCHAR), '')
                ), '||')) AS recipients,
                lower(nullif(trim(CAST(url AS VARCHAR)), '')) AS full_url,
                {email_size_expression} AS email_size,
                {email_attachments_expression} AS email_attachments,
                nullif(trim(CAST(filename AS VARCHAR)), '') AS file_name,
                CAST(event_id AS VARCHAR) AS event_id
            FROM raw_events
            WHERE timestamp IS NOT NULL
              AND event_user IS NOT NULL
              AND trim(CAST(event_user AS VARCHAR)) <> ''
        ),
        first_seen AS (
            SELECT *,
                CASE WHEN pc IS NOT NULL AND event_ts = min(event_ts) OVER (
                    PARTITION BY user_id, pc
                ) THEN 1 ELSE 0 END AS is_new_pc,
                CASE WHEN activity IS NOT NULL AND event_ts = min(event_ts) OVER (
                    PARTITION BY user_id, source, activity
                ) THEN 1 ELSE 0 END AS is_new_activity,
                CASE WHEN source='http' AND host IS NOT NULL
                     AND event_ts = min(event_ts) OVER (
                         PARTITION BY user_id, host
                     ) THEN 1 ELSE 0 END AS is_new_host,
                CASE WHEN source='file' AND extension IS NOT NULL
                     AND event_ts = min(event_ts) OVER (
                         PARTITION BY user_id, extension
                     ) THEN 1 ELSE 0 END AS is_new_extension,
                CASE WHEN source='email' AND recipients IS NOT NULL
                     AND event_ts = min(event_ts) OVER (
                         PARTITION BY user_id, recipients
                     ) THEN 1 ELSE 0 END AS is_new_recipient
            FROM base
        ),
        ordered AS (
            SELECT *,
                lag(source) OVER (
                    PARTITION BY user_id ORDER BY event_ts, source, event_id
                ) AS previous_source,
                lag(event_ts) OVER (
                    PARTITION BY user_id ORDER BY event_ts, source, event_id
                ) AS previous_event_ts,
                lag(source, 2) OVER (
                    PARTITION BY user_id ORDER BY event_ts, source, event_id
                ) AS previous_source_2,
                lag(event_ts, 2) OVER (
                    PARTITION BY user_id ORDER BY event_ts, source, event_id
                ) AS previous_event_ts_2,
                count(*) OVER (
                    PARTITION BY user_id ORDER BY event_ts
                    RANGE BETWEEN INTERVAL 5 MINUTE PRECEDING AND CURRENT ROW
                ) AS events_5m,
                count(*) OVER (
                    PARTITION BY user_id ORDER BY event_ts
                    RANGE BETWEEN INTERVAL 15 MINUTE PRECEDING AND CURRENT ROW
                ) AS events_15m,
                count(*) OVER (
                    PARTITION BY user_id ORDER BY event_ts
                    RANGE BETWEEN INTERVAL 60 MINUTE PRECEDING AND CURRENT ROW
                ) AS events_60m
            FROM first_seen
        )
        SELECT *,
            date_diff('second', previous_event_ts, event_ts) AS inter_event_seconds,
            CASE WHEN previous_source IS NOT NULL AND previous_source <> source
                 AND previous_event_ts < event_ts
                 THEN 1 ELSE 0 END AS is_cross_modal_transition,
            CASE WHEN previous_source='device' AND source='file'
                 AND previous_event_ts < event_ts
                 AND date_diff('minute', previous_event_ts, event_ts) <= 60
                 THEN 1 ELSE 0 END AS is_device_to_file,
            CASE WHEN previous_source='file' AND source='http'
                 AND previous_event_ts < event_ts
                 AND date_diff('minute', previous_event_ts, event_ts) <= 60
                 THEN 1 ELSE 0 END AS is_file_to_http,
            CASE WHEN previous_source='device' AND source='http'
                 AND previous_event_ts < event_ts
                 AND date_diff('minute', previous_event_ts, event_ts) <= 60
                 THEN 1 ELSE 0 END AS is_device_to_http,
            CASE WHEN previous_source_2='device' AND previous_source='file'
                 AND source='http' AND previous_event_ts_2 < previous_event_ts
                 AND previous_event_ts < event_ts
                 AND date_diff('minute', previous_event_ts_2, event_ts) <= 60
                 THEN 1 ELSE 0 END AS is_device_file_http_sequence
        FROM ordered
        """
    )
    return con.execute("SELECT COUNT(*) FROM event_features").fetchone()[0]


def aggregate_window_sql(window_name: str, interval: str) -> str:
    window_hours = {"1h": 1.0, "4h": 4.0, "1d": 24.0}[window_name]
    modality_counts = ",\n".join(
        f"count_if(source='{m}')::BIGINT AS {m}_events,\n"
        f"count_if(source='{m}' AND (hour(event_ts)<7 OR hour(event_ts)>=19))"
        f"::BIGINT AS {m}_after_hours_events,\n"
        f"count_if(source='{m}' AND is_new_pc=1)::BIGINT AS {m}_new_pc_events,\n"
        f"count_if(source='{m}' AND is_new_activity=1)::BIGINT "
        f"AS {m}_new_activity_events"
        for m in MODALITIES
    )
    return f"""
        CREATE TEMP TABLE aggregate_{window_name} AS
        SELECT
            md5(user_id || '|' || CAST(window_start AS VARCHAR) || '|{window_name}')
                AS window_id,
            user_id,
            window_start,
            window_start + INTERVAL '{interval}' AS window_end,
            count(*)::BIGINT AS total_events,
            count(DISTINCT source)::TINYINT AS active_modalities,
            count(DISTINCT pc)::BIGINT AS distinct_pcs,
            count(DISTINCT event_ts)::BIGINT AS distinct_event_timestamps,
            date_diff('second', min(event_ts), max(event_ts))::BIGINT
                AS activity_span_seconds,
            count_if(hour(event_ts)<7 OR hour(event_ts)>=19)::BIGINT
                AS after_hours_events,
            count_if(isodow(event_ts) IN (6,7))::BIGINT AS weekend_events,
            count(*) / {window_hours}
                AS events_per_window_hour,
            avg(inter_event_seconds) AS mean_inter_event_seconds,
            stddev_samp(inter_event_seconds) AS std_inter_event_seconds,
            min(inter_event_seconds) AS min_inter_event_seconds,
            max(inter_event_seconds) AS max_inter_event_seconds,
            max(events_5m)::BIGINT AS max_events_5m,
            max(events_15m)::BIGINT AS max_events_15m,
            max(events_60m)::BIGINT AS max_events_60m,
            count_if(events_15m >= 5)::BIGINT AS events_in_dense_15m,
            count_if(is_new_pc=1)::BIGINT AS new_pc_events,
            count_if(is_new_activity=1)::BIGINT AS new_activity_events,
            count_if(is_device_to_file=1)::BIGINT AS device_to_file_transitions,
            count_if(is_file_to_http=1)::BIGINT AS file_to_http_transitions,
            count_if(is_device_to_http=1)::BIGINT AS device_to_http_transitions,
            count_if(is_device_file_http_sequence=1)::BIGINT
                AS device_file_http_sequences,
            count_if(is_cross_modal_transition=1)::BIGINT AS cross_modal_transitions,
            count_if(source='logon' AND activity='logon')::BIGINT
                AS logon_login_events,
            count_if(source='logon' AND activity='logoff')::BIGINT
                AS logon_logoff_events,
            count_if(source='device' AND activity='connect')::BIGINT
                AS device_connect_events,
            count_if(source='device' AND activity='disconnect')::BIGINT
                AS device_disconnect_events,
            {modality_counts},
            count(DISTINCT host) FILTER (WHERE source='http')::BIGINT
                AS http_unique_hosts,
            count(DISTINCT full_url) FILTER (WHERE source='http')::BIGINT
                AS http_unique_urls,
            count_if(source='http' AND is_new_host=1)::BIGINT
                AS http_new_host_events,
            count(DISTINCT extension) FILTER (WHERE source='file')::BIGINT
                AS file_unique_extensions,
            count_if(source='file' AND is_new_extension=1)::BIGINT
                AS file_new_extension_events,
            count(DISTINCT recipients) FILTER (WHERE source='email')::BIGINT
                AS email_unique_recipients,
            count_if(source='email' AND is_new_recipient=1)::BIGINT
                AS email_new_recipient_events,
            avg(email_size) FILTER (WHERE source='email') AS email_mean_size,
            max(email_size) FILTER (WHERE source='email') AS email_max_size,
            sum(email_size) FILTER (WHERE source='email') AS email_total_size,
            sum(email_attachments) FILTER (WHERE source='email')
                AS email_attachments_sum,
            count(DISTINCT file_name) FILTER (WHERE source='file')::BIGINT
                AS file_unique_names
        FROM (
            SELECT *, time_bucket(INTERVAL '{interval}', event_ts) AS window_start
            FROM event_features
        )
        GROUP BY user_id, window_start
    """


def add_past_only_history(con: duckdb.DuckDBPyConnection, window_name: str) -> None:
    fields = []
    for name in HISTORY_FEATURES:
        mean = f"history_{name}_mean_30"
        std = f"history_{name}_std_30"
        fields.extend(
            [
                f"avg({name}) OVER hist AS {mean}",
                f"stddev_samp({name}) OVER hist AS {std}",
                (
                    f"CASE WHEN stddev_samp({name}) OVER hist > 0 "
                    f"THEN ({name} - avg({name}) OVER hist) / "
                    f"stddev_samp({name}) OVER hist ELSE NULL END "
                    f"AS history_{name}_zscore"
                ),
                (
                    f"CASE WHEN avg({name}) OVER hist > 0 "
                    f"THEN {name} / avg({name}) OVER hist ELSE NULL END "
                    f"AS history_{name}_ratio"
                ),
            ]
        )
    fields.extend(
        [
            "count(*) OVER hist AS history_windows_30",
            (
                "date_diff('day', lag(window_start) OVER user_order, window_start) "
                "AS history_days_since_last_active"
            ),
        ]
    )
    con.execute(
        f"""
        CREATE TEMP TABLE enriched_{window_name} AS
        SELECT *,
            {", ".join(fields)}
        FROM aggregate_{window_name}
        WINDOW
            user_order AS (
                PARTITION BY user_id ORDER BY window_start
            ),
            hist AS (
                PARTITION BY user_id ORDER BY window_start
                ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
            )
        """
    )


def prepare(
    events_dir: Path = DEFAULT_EVENTS,
    stage1_dir: Path = DEFAULT_STAGE1,
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    overwrite: bool = False,
    memory_limit: str = "8GB",
    threads: int = 4,
) -> dict[str, Any]:
    events_dir = events_dir.resolve()
    stage1_dir = stage1_dir.resolve()
    output_dir = output_dir.resolve()
    if not events_dir.exists():
        raise FileNotFoundError(events_dir)
    if not stage1_dir.exists():
        raise FileNotFoundError(stage1_dir)
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"{output_dir} exists; pass --overwrite to replace it.")

    staging = output_dir.with_name(output_dir.name + ".building")
    if staging.exists():
        shutil.rmtree(staging)
    folders = ("features", "labels", "splits", "metadata", "reports", "duckdb_temp")
    for folder in folders:
        (staging / folder).mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    report: dict[str, Any] = {}
    try:
        con.execute(f"SET memory_limit={quote(memory_limit)}")
        con.execute(f"SET threads={int(threads)}")
        con.execute("SET preserve_insertion_order=false")
        con.execute("SET temp_directory=" + quote(staging / "duckdb_temp"))

        source_rows = build_event_features(con, events_dir)
        if source_rows == 0:
            raise RuntimeError("No valid source events were found.")

        split_files: dict[str, list[Path]] = {}
        for name in WINDOWS:
            split_files[name] = [
                stage1_dir / "splits" / f"{name}_{split}.parquet"
                for split in ("train", "validation", "test")
            ]
            missing = [path for path in split_files[name] if not path.exists()]
            if missing:
                raise FileNotFoundError(missing[0])
            con.execute(
                f"CREATE VIEW stage1_splits_{name} AS SELECT * FROM read_parquet("
                + parquet_list(split_files[name])
                + ", union_by_name=true)"
            )
            con.execute(aggregate_window_sql(name, WINDOWS[name]))
            add_past_only_history(con, name)

            # Stage 1 split membership is authoritative and is not recomputed.
            con.execute(
                f"""
                CREATE TEMP TABLE final_{name} AS
                SELECT e.*, s.split
                FROM enriched_{name} e
                JOIN stage1_splits_{name} s USING (window_id)
                """
            )
            expected = con.execute(
                f"SELECT COUNT(*) FROM stage1_splits_{name}"
            ).fetchone()[0]
            actual = con.execute(f"SELECT COUNT(*) FROM final_{name}").fetchone()[0]
            if actual != expected:
                raise RuntimeError(
                    f"{name}: feature/split row mismatch ({actual} != {expected})."
                )

            feature_cols = feature_names()
            missing_features = set(feature_cols) - {
                row[0]
                for row in con.execute(
                    f"DESCRIBE SELECT * FROM final_{name}"
                ).fetchall()
            }
            if missing_features:
                raise RuntimeError(
                    f"{name}: missing engineered columns {sorted(missing_features)}"
                )

            con.execute(
                "COPY (SELECT window_id, user_id, window_start, window_end, split, "
                + ", ".join(feature_cols)
                + f" FROM final_{name}) TO "
                + quote(staging / "features" / f"user_{name}.parquet")
                + " (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            con.execute(
                f"COPY (SELECT window_id, user_id, window_start, window_end, split "
                f"FROM final_{name}) TO "
                + quote(staging / "metadata" / f"window_index_{name}.parquet")
                + " (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            label_file = stage1_dir / "labels" / f"window_labels_{name}.parquet"
            if not label_file.exists():
                raise FileNotFoundError(label_file)
            con.execute(
                f"COPY (SELECT * FROM read_parquet({quote(label_file)})) TO "
                + quote(staging / "labels" / f"window_labels_{name}.parquet")
                + " (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            for split in ("train", "validation", "test"):
                con.execute(
                    f"COPY (SELECT * FROM final_{name} WHERE split='{split}') TO "
                    + quote(staging / "splits" / f"{name}_{split}.parquet")
                    + " (FORMAT PARQUET, COMPRESSION ZSTD)"
                )

            stats = con.execute(
                f"""
                SELECT split, count(*) AS rows,
                       sum(l.observable_label) AS observable_positive_windows,
                       avg(l.observable_label) AS observable_prevalence,
                       sum(l.incident_overlap) AS incident_overlap_windows,
                       avg(l.incident_overlap) AS incident_overlap_prevalence
                FROM final_{name} f
                JOIN read_parquet({quote(label_file)}) l USING (window_id)
                GROUP BY split
                ORDER BY CASE split WHEN 'train' THEN 1
                                    WHEN 'validation' THEN 2 ELSE 3 END
                """
            ).fetchall()
            report[name] = {
                "rows": actual,
                "feature_count": len(feature_cols),
                "splits": [
                    {
                        "split": row[0],
                        "rows": row[1],
                        "observable_positive_windows": row[2],
                        "observable_prevalence": row[3],
                        "incident_overlap_windows": row[4],
                        "incident_overlap_prevalence": row[5],
                    }
                    for row in stats
                ],
            }

        write_json(
            staging / "features" / "feature_columns.json",
            {
                "version": "model_ready_v2_stage2",
                "feature_columns_by_window": {
                    name: feature_names() for name in WINDOWS
                },
                "metadata_columns": [
                    "window_id",
                    "user_id",
                    "window_start",
                    "window_end",
                    "split",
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
                    "incident_id",
                    "scenario",
                ],
                "history_policy": (
                    "Rolling baselines use only the 30 preceding active windows "
                    "for the same user; the current window is excluded."
                ),
                "novelty_policy": (
                    "Novelty flags mark the first appearance in the chronological "
                    "observed event history for that user."
                ),
            },
        )
        write_json(
            staging / "reports" / "stage2_report.json",
            {
                "dataset": "CERT r4.2",
                "version": "model_ready_v2_stage2",
                "source_event_rows_used": source_rows,
                "window_rows": report,
                "feature_families": [
                    "Stage 1 count and temporal foundations",
                    "per-modality counts and novelty",
                    "first-seen user PC, activity, HTTP host, file extension and email recipient features",  # noqa: E501
                    "5/15/60-minute rolling event intensity",
                    "adjacent cross-modal transitions with a maximum 60-minute gap for selected paths",  # noqa: E501
                    "logon/device action counts, HTTP URL diversity, email size/attachments and file-name diversity",  # noqa: E501
                    "past-only rolling user baselines over 30 preceding active windows",
                    "inter-event gap statistics",
                ],
                "leakage_controls": [
                    "No labels, scenario, incident IDs, LDAP or psychometric fields enter feature calculations.",  # noqa: E501
                    "Novelty is based on first chronological appearance, never future frequency.",  # noqa: E501
                    "Personal baselines exclude the current window and use only preceding active windows.",  # noqa: E501
                    "The Stage 1 chronological split membership is reused exactly.",
                    "All label tables are copied separately and never joined into feature output.",  # noqa: E501
                ],
                "limitations": [
                    "Novelty is relative to the beginning of the available CERT observation period, not necessarily the user's true lifetime history.",  # noqa: E501
                    "Recipient novelty treats the normalized combined To/Cc/Bcc string as one observed value; it does not resolve individual addresses.",  # noqa: E501
                    "Cross-modal transition features use adjacent events in timestamp order; they do not prove causality or malicious intent.",  # noqa: E501
                    "Personal baselines use the previous 30 active windows, which may span different calendar durations for users with sparse activity.",  # noqa: E501
                    "Only active user-windows are emitted; absent windows are not labelled benign.",  # noqa: E501
                    "The current temporal split may place windows from one long incident in multiple partitions.",  # noqa: E501
                ],
            },
        )
        write_json(
            staging / "manifest.json",
            {
                "dataset": "CERT r4.2",
                "version": "model_ready_v2_stage2",
                "input_events_dir": str(events_dir),
                "stage1_dir": str(stage1_dir),
                "source_event_rows_used": source_rows,
                "window_rows": {name: report[name]["rows"] for name in WINDOWS},
                "outputs": [
                    "features/user_{1h,4h,1d}.parquet",
                    "features/feature_columns.json",
                    "labels/window_labels_{1h,4h,1d}.parquet",
                    "metadata/window_index_{1h,4h,1d}.parquet",
                    "splits/{1h,4h,1d}_{train,validation,test}.parquet",
                    "reports/stage2_report.json",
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
    print(f"[prepare-cert-v2-stage2] Completed: {output_dir}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Engineer past-only behavioral and multimodal CERT features (stage 2)."  # noqa: E501
    )
    parser.add_argument("--events-dir", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--stage1-dir", type=Path, default=DEFAULT_STAGE1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    prepare(
        events_dir=args.events_dir,
        stage1_dir=args.stage1_dir,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
