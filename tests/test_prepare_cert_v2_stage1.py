from __future__ import annotations

from datetime import date, timedelta

import duckdb
import pytest

from scripts.prepare_cert_v2_stage1 import (
    chronological_cutoffs,
    create_temp_table_from_query,
    normalize_id_sql,
)


def test_normalize_cert_event_id_removes_braces_and_lowercases() -> None:
    con = duckdb.connect(":memory:")
    try:
        expression = normalize_id_sql("' {AbC-123} '")
        value = con.execute(f"SELECT {expression}").fetchone()[0]
        assert value == "abc-123"
    finally:
        con.close()


def test_chronological_cutoffs_use_ordered_unique_dates() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sample (window_start TIMESTAMP)")
        start = date(2020, 1, 1)
        con.executemany(
            "INSERT INTO sample VALUES (?)",
            [(start + timedelta(days=index),) for index in range(20)],
        )
        train_end, validation_end, count = chronological_cutoffs(con, "sample")
        assert count == 20
        assert train_end == date(2020, 1, 14)
        assert validation_end == date(2020, 1, 17)
    finally:
        con.close()


def test_chronological_cutoffs_reject_too_few_dates() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sample (window_start TIMESTAMP)")
        con.executemany(
            "INSERT INTO sample VALUES (?)",
            [(date(2020, 1, 1) + timedelta(days=i),) for i in range(9)],
        )
        with pytest.raises(RuntimeError, match="at least 10 required"):
            chronological_cutoffs(con, "sample")
    finally:
        con.close()



@pytest.mark.parametrize("window_name", ["windows_1h", "windows_4h", "windows_1d"])
def test_window_query_is_materialized_as_named_temp_table(
    window_name: str,
) -> None:
    con = duckdb.connect(":memory:")
    try:
        create_temp_table_from_query(
            con,
            window_name,
            "SELECT 1::INTEGER AS total_events",
        )
        assert con.execute(f"SELECT total_events FROM {window_name}").fetchone() == (
            1,
        )
    finally:
        con.close()
