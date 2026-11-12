from __future__ import annotations

from pathlib import Path

import duckdb

from scripts.prepare_cert_v2_stage2 import (
    add_past_only_history,
    aggregate_window_sql,
    build_event_features,
    feature_names,
)


def test_feature_whitelist_contains_behavioral_and_fusion_features() -> None:
    names = feature_names()
    assert "http_new_host_events" in names
    assert "file_new_extension_events" in names
    assert "device_to_file_transitions" in names
    assert "device_file_http_sequences" in names
    assert "history_total_events_zscore" in names
    assert "email_attachments_sum" in names
    assert "device_connect_events" in names
    assert len(names) == len(set(names))


def test_aggregate_sql_uses_aligned_window_id_and_multimodal_features() -> None:
    query = aggregate_window_sql("1h", "1 hour")
    assert "md5(user_id || '|' || CAST(window_start AS VARCHAR) || '|1h')" in query
    assert "device_to_file_transitions" in query
    assert "http_unique_hosts" in query
    assert "events_per_window_hour" in query


def test_personal_history_excludes_current_window() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE aggregate_1h (
                user_id VARCHAR,
                window_start TIMESTAMP,
                total_events BIGINT,
                logon_events BIGINT,
                device_events BIGINT,
                http_events BIGINT,
                email_events BIGINT,
                file_events BIGINT
            )
            """
        )
        con.executemany(
            "INSERT INTO aggregate_1h VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("u1", "2020-01-01 00:00:00", 10, 2, 2, 2, 2, 2),
                ("u1", "2020-01-01 01:00:00", 20, 4, 4, 4, 4, 4),
            ],
        )
        add_past_only_history(con, "1h")
        first, second = con.execute(
            """
            SELECT history_total_events_mean_30,
                   history_windows_30,
                   history_total_events_zscore
            FROM enriched_1h
            ORDER BY window_start
            """
        ).fetchall()
        assert first == (None, 0, None)
        assert second[0] == 10.0
        assert second[1] == 1
    finally:
        con.close()


def test_event_features_are_chronological_and_capture_novelty(
    tmp_path: Path,
) -> None:
    parquet = tmp_path / "events.parquet"
    parquet_sql_path = str(parquet).replace("\\", "/").replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"""
            COPY (
                SELECT * FROM (
                    VALUES
                    (TIMESTAMP '2020-01-01 00:00:00', 'device', '1', 'u1', 'pc1',
                     'Connect', NULL, NULL, NULL, NULL, NULL, NULL, NULL),
                    (TIMESTAMP '2020-01-01 00:01:00', 'file', '2', 'u1', 'pc1',
                     'Open', NULL, 'report.pdf', NULL, NULL, NULL, NULL, NULL),
                    (TIMESTAMP '2020-01-01 00:02:00', 'http', '3', 'u1', 'pc1',
                     NULL, 'https://example.test/path', NULL, NULL, NULL, NULL,
                     NULL, NULL),
                    (TIMESTAMP '2020-01-01 00:03:00', 'http', '4', 'u1', 'pc1',
                     NULL, 'https://example.test/other', NULL, NULL, NULL, NULL,
                     NULL, NULL),
                    (TIMESTAMP '2020-01-01 00:04:00', 'email', '5', 'u1', 'pc1',
                     NULL, NULL, NULL, 'alice@example.test', NULL, NULL, 100, 2)
                ) AS t(timestamp, source, event_id, event_user, pc, activity,
                       url, filename, "to", cc, bcc, size, attachments)
            ) TO '{parquet_sql_path}' (FORMAT PARQUET)
            """
        )
    finally:
        con.close()

    con = duckdb.connect(":memory:")
    try:
        count = build_event_features(con, tmp_path)
        assert count == 5
        rows = con.execute(
            """
            SELECT source, is_new_pc, is_new_activity, is_new_host,
                   is_new_extension, is_device_to_file, is_file_to_http,
                   is_device_file_http_sequence
            FROM event_features
            ORDER BY event_ts
            """
        ).fetchall()
        assert rows[0][1:3] == (1, 1)
        assert rows[1][1:3] == (0, 1)
        assert rows[1][4] == 1
        assert rows[1][5] == 1
        assert rows[2][3] == 1
        assert rows[2][6] == 1
        assert rows[2][7] == 1
        assert rows[3][3] == 0

        con.execute(aggregate_window_sql("1h", "1 hour"))
        aggregate = con.execute(
            """
            SELECT http_unique_hosts, http_unique_urls, email_mean_size,
                   email_max_size, email_total_size, email_attachments_sum,
                   file_unique_names, logon_login_events, device_connect_events
            FROM aggregate_1h
            """
        ).fetchone()
        assert aggregate == (1, 2, 100.0, 100.0, 100.0, 2.0, 1, 0, 1)
    finally:
        con.close()


def test_optional_email_numeric_fields_can_be_absent(tmp_path: Path) -> None:
    parquet = tmp_path / "events.parquet"
    parquet_sql_path = str(parquet).replace("\\", "/").replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"""
            COPY (
                SELECT * FROM (
                    VALUES
                    (TIMESTAMP '2020-01-01 00:00:00', 'email', '1', 'u1',
                     'pc1', NULL, NULL, NULL, 'a@example.test', NULL, NULL)
                ) AS t(timestamp, source, event_id, event_user, pc, activity,
                       url, filename, "to", cc, bcc)
            ) TO '{parquet_sql_path}' (FORMAT PARQUET)
            """
        )
    finally:
        con.close()

    con = duckdb.connect(":memory:")
    try:
        assert build_event_features(con, tmp_path) == 1
        row = con.execute(
            "SELECT email_size, email_attachments FROM event_features"
        ).fetchone()
        assert row == (None, None)
        con.execute(aggregate_window_sql("1h", "1 hour"))
        aggregate = con.execute(
            "SELECT email_mean_size, email_attachments_sum FROM aggregate_1h"
        ).fetchone()
        assert aggregate == (None, None)
    finally:
        con.close()
