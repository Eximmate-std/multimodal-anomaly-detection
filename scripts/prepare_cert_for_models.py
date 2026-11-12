
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import duckdb


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

EVENTS_DIR = (
    ROOT / "data" / "processed" / "cert_r4.2" / "events"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "cert_r4.2" / "model_ready"
)

EXPECTED_EVENTS = 32_770_222
EXPECTED_OBSERVABLES = 7_323
EXPECTED_INCIDENTS = 70
EXPECTED_ALTERNATE_EVENTS = 50

THREADS = 4


# ============================================================
# Helpers
# ============================================================

def log(message: str) -> None:
    print(f"[prepare-cert] {message}", flush=True)


def quote_sql(value: str | Path) -> str:
    value = str(value).replace("'", "''")
    return "'" + value + "'"


def quote_identifier(value: str) -> str:
    value = value.replace('"', '""')
    return '"' + value + '"'


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )


def find_observable_file() -> Path:
    search_root = ROOT / "data"

    if not search_root.exists():
        raise FileNotFoundError(search_root)

    matches = list(search_root.rglob("observable_matching.csv"))

    # The audit output is normally stored in reports/cert_audit.
    if not matches:
        matches = list(
            (ROOT / "reports").rglob("observable_matching.csv")
        )

    if not matches:
        raise FileNotFoundError(
            "Не найден observable_matching.csv"
        )

    if len(matches) > 1:
        paths = "\n".join(str(p) for p in matches)

        raise RuntimeError(
            "Найдено несколько observable_matching.csv:\n"
            + paths
            + "\nОставь один актуальный файл."
        )

    return matches[0]


def get_parquet_files(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(
            f"Не найдена директория: {directory}"
        )

    files = sorted(directory.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"В директории нет Parquet: {directory}"
        )

    return files


def parquet_list_sql(files: list[Path]) -> str:
    return "[" + ", ".join(
        quote_sql(path) for path in files
    ) + "]"


def get_columns(
    con: duckdb.DuckDBPyConnection,
    query: str,
) -> list[str]:
    return [
        row[0]
        for row in con.execute(
            "DESCRIBE " + query
        ).fetchall()
    ]


def normalize_id_sql(expression: str) -> str:
    """
    Normalize an event ID:
    - cast to VARCHAR;
    - trim whitespace;
    - remove one pair of surrounding braces.

    chr(123) and chr(125) represent { and }.
    This avoids Python f-string brace parsing entirely.
    """

    value = "trim(CAST(" + expression + " AS VARCHAR))"

    return (
        "CASE "
        "WHEN starts_with(" + value + ", chr(123)) "
        "AND ends_with(" + value + ", chr(125)) "
        "THEN substr(" + value + ", 2, length(" + value + ") - 2) "
        "ELSE " + value + " "
        "END"
    )



def save_matching_diagnostics(
    con: duckdb.DuckDBPyConnection,
    output_path: Path,
) -> dict[str, Any]:

    log("Running memory-efficient matching diagnostics...")

    # --------------------------------------------------------
    # 1. Source distributions
    # --------------------------------------------------------

    parquet_sources = con.execute(
        """
        SELECT
            lower(trim(CAST(source AS VARCHAR))) AS source,
            COUNT(*) AS rows
        FROM events_raw
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    observable_sources = con.execute(
        """
        SELECT
            source,
            COUNT(*) AS rows
        FROM observable
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    # --------------------------------------------------------
    # 2. Small samples
    # --------------------------------------------------------

    parquet_samples = con.execute(
        """
        SELECT
            CAST(source AS VARCHAR),
            CAST(event_id AS VARCHAR),
            normalized_source,
            normalized_event_id
        FROM events_normalized
        LIMIT 20
        """
    ).fetchall()

    observable_samples = con.execute(
        """
        SELECT
            source,
            normalized_event_id,
            scenario,
            incident_user
        FROM observable
        LIMIT 20
        """
    ).fetchall()

    # --------------------------------------------------------
    # 3. Build a small lookup table from observable IDs
    # --------------------------------------------------------

    log("Building small observable lookup tables...")

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE observable_keys AS
        SELECT DISTINCT
            source,
            normalized_event_id
        FROM observable
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE observable_ids AS
        SELECT DISTINCT
            normalized_event_id
        FROM observable
        """
    )

    # --------------------------------------------------------
    # 4. Probe source events using the small lookup tables
    #
    # IMPORTANT:
    # The large event table is scanned, but never DISTINCT-ed.
    # The hash table is built from the small observable side.
    # --------------------------------------------------------

    log("Checking composite keys (source, event_id)...")

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE composite_probe AS
        SELECT
            o.source,
            o.normalized_event_id,
            COUNT(*) AS matched_rows
        FROM observable_keys AS o
        INNER JOIN events_normalized AS e
            ON e.normalized_source = o.source
            AND e.normalized_event_id = o.normalized_event_id
        GROUP BY
            o.source,
            o.normalized_event_id
        """
    )

    composite_matches = con.execute(
        """
        SELECT COUNT(*)
        FROM composite_probe
        """
    ).fetchone()[0]

    # --------------------------------------------------------
    # 5. Probe IDs without source
    # --------------------------------------------------------

    log("Checking event IDs without source restriction...")

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE id_probe AS
        SELECT
            o.normalized_event_id,
            COUNT(*) AS matched_rows
        FROM observable_ids AS o
        INNER JOIN events_normalized AS e
            ON e.normalized_event_id = o.normalized_event_id
        GROUP BY o.normalized_event_id
        """
    )

    id_only_matches = con.execute(
        """
        SELECT COUNT(*)
        FROM id_probe
        """
    ).fetchone()[0]

    # --------------------------------------------------------
    # 6. Whitespace diagnostic
    #
    # This is diagnostic only.
    # No whitespace-stripped matching is used for labels.
    # --------------------------------------------------------

    log("Checking IDs after whitespace removal...")

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE compact_observable_ids AS
        SELECT DISTINCT
            regexp_replace(
                normalized_event_id,
                '[[:space:]]',
                '',
                'g'
            ) AS compact_id
        FROM observable
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE compact_probe AS
        SELECT
            o.compact_id
        FROM compact_observable_ids AS o
        SEMI JOIN events_normalized AS e
            ON regexp_replace(
                e.normalized_event_id,
                '[[:space:]]',
                '',
                'g'
            ) = o.compact_id
        GROUP BY o.compact_id
        """
    )

    compact_id_matches = con.execute(
        """
        SELECT COUNT(*)
        FROM compact_probe
        """
    ).fetchone()[0]

    # --------------------------------------------------------
    # 7. Per-source statistics
    #
    # Join only two small tables:
    # observable_keys and composite_probe.
    # --------------------------------------------------------

    per_source = con.execute(
        """
        SELECT
            o.source,
            COUNT(*) AS observable_ids,
            COUNT(p.normalized_event_id) AS matched_ids,
            COALESCE(SUM(p.matched_rows), 0) AS matched_source_rows
        FROM observable_keys AS o
        LEFT JOIN composite_probe AS p
            ON p.source = o.source
            AND p.normalized_event_id = o.normalized_event_id
        GROUP BY o.source
        ORDER BY o.source
        """
    ).fetchall()

    # --------------------------------------------------------
    # 8. Build report
    # --------------------------------------------------------

    diagnostics = {
        "parquet_sources": [
            {
                "source": row[0],
                "rows": row[1],
            }
            for row in parquet_sources
        ],
        "observable_sources": [
            {
                "source": row[0],
                "rows": row[1],
            }
            for row in observable_sources
        ],
        "parquet_samples": [
            {
                "source": row[0],
                "event_id": row[1],
                "normalized_source": row[2],
                "normalized_event_id": row[3],
            }
            for row in parquet_samples
        ],
        "observable_samples": [
            {
                "source": row[0],
                "normalized_event_id": row[1],
                "scenario": row[2],
                "incident_user": row[3],
            }
            for row in observable_samples
        ],
        "composite_key_matches": composite_matches,
        "id_only_matches": id_only_matches,
        "compact_id_matches_diagnostic_only": compact_id_matches,
        "per_source": [
            {
                "source": row[0],
                "observable_ids": row[1],
                "matched_ids": row[2],
                "matched_source_rows": row[3],
            }
            for row in per_source
        ],
    }

    write_json(output_path, diagnostics)

    # --------------------------------------------------------
    # 9. Console output
    # --------------------------------------------------------

    log("PARQUET SOURCES:")

    for row in parquet_sources:
        log(f"  {row[0]}: {row[1]:,}")

    log("OBSERVABLE SOURCES:")

    for row in observable_sources:
        log(f"  {row[0]}: {row[1]:,}")

    log(f"Composite key matches: {composite_matches:,}")
    log(f"Matches by event_id only: {id_only_matches:,}")

    log(
        "Matches after whitespace removal "
        "(diagnostic only): "
        f"{compact_id_matches:,}"
    )

    log("MATCHES BY SOURCE:")

    for row in per_source:
        log(
            f"  {row[0]}: "
            f"{row[2]:,}/{row[1]:,} IDs; "
            f"{row[3]:,} source rows"
        )

    log(f"Diagnostic JSON: {output_path}")

    return diagnostics


# ============================================================
# Main
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild only model_ready directory.",
    )

    args = parser.parse_args()

    log(f"Project root: {ROOT}")
    log(f"Input events: {EVENTS_DIR}")
    log(f"Output: {OUTPUT_DIR}")

    if OUTPUT_DIR.exists():

        if not args.overwrite:
            raise FileExistsError(
                f"{OUTPUT_DIR} уже существует. "
                "Проверь содержимое и используй --overwrite."
            )

        log("Removing previous model_ready directory...")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True)

    events_output = OUTPUT_DIR / "events_corrected"
    features_dir = OUTPUT_DIR / "features"
    splits_dir = OUTPUT_DIR / "splits"
    reports_dir = OUTPUT_DIR / "reports"
    temp_dir = OUTPUT_DIR / "duckdb_temp"

    for directory in (
        events_output,
        features_dir,
        splits_dir,
        reports_dir,
        temp_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    observable_path = find_observable_file()
    parquet_files = get_parquet_files(EVENTS_DIR)

    log(f"Observable matching: {observable_path}")
    log(f"Parquet fragments found: {len(parquet_files)}")

    database_path = OUTPUT_DIR / "preparation.duckdb"

    con = duckdb.connect(str(database_path))
    con.execute("SET preserve_insertion_order = false")

    con.execute(
        "SET temp_directory = " + quote_sql(temp_dir)
    )
    con.execute(f"SET threads = {THREADS}")
    con.execute("SET preserve_insertion_order = false")

    try:

        # ----------------------------------------------------
        # 1. Read source Parquet
        # ----------------------------------------------------

        log("Registering existing event Parquet files...")

        con.execute(
            """
            CREATE VIEW events_raw AS
            SELECT *
            FROM read_parquet(
            """ + parquet_list_sql(parquet_files) + """,
                union_by_name = true
            )
            """
        )

        event_columns = get_columns(
            con,
            "SELECT * FROM events_raw",
        )

        required = {
            "timestamp",
            "source",
            "event_id",
            "event_user",
            "pc",
        }

        missing = required - set(event_columns)

        if missing:
            raise RuntimeError(
                "Отсутствуют поля в Parquet: "
                + ", ".join(sorted(missing))
            )

        total_events = con.execute(
            "SELECT COUNT(*) FROM events_raw"
        ).fetchone()[0]

        log(f"Events in source Parquet: {total_events:,}")

        if total_events != EXPECTED_EVENTS:
            raise RuntimeError(
                f"Ожидалось {EXPECTED_EVENTS:,} событий, "
                f"получено {total_events:,}."
            )

        # ----------------------------------------------------
        # 2. Read observable matching
        # ----------------------------------------------------

        log("Loading observable_matching.csv...")

        con.execute(
            """
            CREATE TABLE observable_raw AS
            SELECT *
            FROM read_csv_auto(
            """ + quote_sql(observable_path) + """,
                header = true,
                all_varchar = true,
                sample_size = -1
            )
            """
        )

        observable_columns = get_columns(
            con,
            "SELECT * FROM observable_raw",
        )

        required = {
            "source",
            "event_id",
            "matched",
            "scenario",
            "incident_user",
            "detail_file",
            "detail_line",
            "detail_user",
        }

        missing = required - set(observable_columns)

        if missing:
            raise RuntimeError(
                "Отсутствуют поля в observable_matching.csv: "
                + ", ".join(sorted(missing))
            )

        observable_id = normalize_id_sql("event_id")

        con.execute(
            """
            CREATE TABLE observable AS
            SELECT
                lower(trim(CAST(source AS VARCHAR))) AS source,
                """ + observable_id + """ AS normalized_event_id,
                try_cast(scenario AS INTEGER) AS scenario,
                trim(CAST(incident_user AS VARCHAR)) AS incident_user,
                trim(CAST(detail_file AS VARCHAR)) AS detail_file,
                try_cast(detail_line AS BIGINT) AS detail_line,
                trim(CAST(detail_user AS VARCHAR)) AS detail_user
            FROM observable_raw
            WHERE lower(trim(CAST(matched AS VARCHAR))) = 'true'
            """
        )

        observable_count = con.execute(
            "SELECT COUNT(*) FROM observable"
        ).fetchone()[0]

        unique_count = con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT source, normalized_event_id
                FROM observable
            )
            """
        ).fetchone()[0]

        incident_count = con.execute(
            """
            SELECT COUNT(DISTINCT detail_file)
            FROM observable
            """
        ).fetchone()[0]

        log(f"Observable records: {observable_count:,}")
        log(f"Unique observable keys: {unique_count:,}")
        log(f"Incidents represented in details: {incident_count:,}")

        if observable_count != EXPECTED_OBSERVABLES:
            raise RuntimeError(
                f"Ожидалось {EXPECTED_OBSERVABLES:,} observable-записей, "
                f"получено {observable_count:,}."
            )

        if unique_count != EXPECTED_OBSERVABLES:
            raise RuntimeError(
                "Число уникальных observable-ключей "
                "не соответствует ожидаемому."
            )

        if incident_count != EXPECTED_INCIDENTS:
            raise RuntimeError(
                f"Ожидалось {EXPECTED_INCIDENTS} инцидентов, "
                f"получено {incident_count}."
            )

        # ----------------------------------------------------
        # 3. Normalize event IDs
        # ----------------------------------------------------

        log("Preparing normalized event IDs...")

        event_id = normalize_id_sql("e.event_id")

        con.execute(
            """
            CREATE VIEW events_normalized AS
            SELECT
                e.*,
                lower(trim(CAST(e.source AS VARCHAR))) AS normalized_source,
                """ + event_id + """ AS normalized_event_id
            FROM events_raw AS e
            """
        )

        # ----------------------------------------------------
        # 4. Diagnostics BEFORE matching
        # ----------------------------------------------------

        diagnostics = save_matching_diagnostics(
            con,
            reports_dir / "matching_diagnostics.json",
        )

        # ----------------------------------------------------
        # 5. Match
        # ----------------------------------------------------

        log("Matching observable events to source events...")

        con.execute(
            """
            CREATE TABLE observable_joined AS
            SELECT
                o.source,
                o.normalized_event_id,
                o.scenario,
                o.incident_user,
                o.detail_file,
                o.detail_line,
                o.detail_user,
                e.event_user,
                e.pc,
                e.timestamp
            FROM observable AS o
            INNER JOIN events_normalized AS e
                ON o.source = e.normalized_source
                AND o.normalized_event_id = e.normalized_event_id
            """
        )

        matched_count = con.execute(
            "SELECT COUNT(*) FROM observable_joined"
        ).fetchone()[0]

        matched_unique = con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT source, normalized_event_id
                FROM observable_joined
            )
            """
        ).fetchone()[0]

        alternate_count = con.execute(
            """
            SELECT COUNT(*)
            FROM observable_joined
            WHERE incident_user IS NOT NULL
              AND event_user IS NOT NULL
              AND trim(incident_user)
                  <> trim(CAST(event_user AS VARCHAR))
            """
        ).fetchone()[0]

        log(f"Matched observable rows: {matched_count:,}")
        log(f"Matched unique keys: {matched_unique:,}")
        log(f"Events under another account: {alternate_count:,}")

        if matched_count != EXPECTED_OBSERVABLES:

            raise RuntimeError(
                "Сопоставление не прошло проверку.\n"
                f"Ожидалось: {EXPECTED_OBSERVABLES:,}\n"
                f"Получено: {matched_count:,}\n"
                f"Совпадения только по ID: "
                f"{diagnostics['id_only_matches']:,}\n"
                f"Совпадения по source: "
                f"{diagnostics['source_only_matches']}\n"
                "Подробности: reports/matching_diagnostics.json"
            )

        if matched_unique != EXPECTED_OBSERVABLES:
            raise RuntimeError(
                "Число уникальных совпадений не равно "
                "ожидаемому числу observable-записей."
            )

        if alternate_count != EXPECTED_ALTERNATE_EVENTS:
            raise RuntimeError(
                f"Ожидалось {EXPECTED_ALTERNATE_EVENTS} событий "
                f"под другой учётной записью, получено {alternate_count}."
            )

        # ----------------------------------------------------
        # 6. Build corrected events
        # ----------------------------------------------------

        log("Building corrected event table...")

        replaced = {
            "observable_label",
            "scenario",
            "incident_user",
            "observable_detail_file",
            "observable_detail_line",
            "observable_detail_user",
            "event_user_differs_from_incident_user",
            "normalized_source",
            "normalized_event_id",
        }

        excluded = [
            name
            for name in event_columns
            if name in replaced
        ]

        exclude_sql = ""

        if excluded:
            exclude_sql = " EXCLUDE (" + ", ".join(
                quote_identifier(name)
                for name in excluded
            ) + ")"

        if "incident_label" in event_columns:
            incident_expression = (
                "COALESCE(try_cast(e.incident_label AS INTEGER), 0)"
            )
        else:
            incident_expression = "0"

        con.execute(
            """
            CREATE TABLE corrected_events AS
            SELECT
                e.*
            """ + exclude_sql + """,
                """ + incident_expression + """ AS incident_label,

                CASE
                    WHEN o.normalized_event_id IS NOT NULL THEN 1
                    ELSE 0
                END AS observable_label,

                o.scenario AS scenario,
                o.incident_user AS incident_user,
                o.detail_file AS observable_detail_file,
                o.detail_line AS observable_detail_line,
                o.detail_user AS observable_detail_user,

                CASE
                    WHEN o.normalized_event_id IS NOT NULL
                     AND o.incident_user IS NOT NULL
                     AND e.event_user IS NOT NULL
                     AND trim(o.incident_user)
                         <> trim(CAST(e.event_user AS VARCHAR))
                    THEN 1
                    ELSE 0
                END AS event_user_differs_from_incident_user

            FROM events_normalized AS e

            LEFT JOIN observable AS o
                ON o.source = e.normalized_source
                AND o.normalized_event_id = e.normalized_event_id
            """
        )

        corrected_count = con.execute(
            "SELECT COUNT(*) FROM corrected_events"
        ).fetchone()[0]

        corrected_observable = con.execute(
            "SELECT SUM(observable_label) FROM corrected_events"
        ).fetchone()[0]

        corrected_alternate = con.execute(
            """
            SELECT SUM(event_user_differs_from_incident_user)
            FROM corrected_events
            """
        ).fetchone()[0]

        log(f"Corrected events: {corrected_count:,}")
        log(f"Observable labels: {corrected_observable:,}")
        log(f"Alternate-account labels: {corrected_alternate:,}")

        if corrected_count != EXPECTED_EVENTS:
            raise RuntimeError("Изменилось число исходных событий.")

        if corrected_observable != EXPECTED_OBSERVABLES:
            raise RuntimeError("Неверное число observable_label.")

        if corrected_alternate != EXPECTED_ALTERNATE_EVENTS:
            raise RuntimeError("Неверное число alternate-account событий.")

        # ----------------------------------------------------
        # 7. Save corrected event Parquet
        # ----------------------------------------------------

        log("Writing corrected event Parquet...")

        con.execute(
            """
            COPY corrected_events
            TO """ + quote_sql(events_output) + """
            (
                FORMAT PARQUET,
                PARTITION_BY (source),
                COMPRESSION ZSTD
            )
            """
        )

        # ----------------------------------------------------
        # 8. Build user-day features
        # ----------------------------------------------------

        log("Building user-day features...")

        corrected_columns = set(
            get_columns(
                con,
                "SELECT * FROM corrected_events",
            )
        )

        expressions = [
            "COUNT(*) AS total_events",
            "COUNT_IF(lower(CAST(source AS VARCHAR)) = 'logon') AS logon_events",
            "COUNT_IF(lower(CAST(source AS VARCHAR)) = 'device') AS device_events",
            "COUNT_IF(lower(CAST(source AS VARCHAR)) = 'http') AS http_events",
            "COUNT_IF(lower(CAST(source AS VARCHAR)) = 'email') AS email_events",
            "COUNT_IF(lower(CAST(source AS VARCHAR)) = 'file') AS file_events",
            "MAX(incident_label) AS incident_label",
            "MAX(observable_label) AS observable_label",
            "COUNT(DISTINCT event_user) AS distinct_event_users",
            "COUNT(DISTINCT pc) AS distinct_pcs",
        ]

        if "activity" in corrected_columns:

            expressions.extend(
                [
                    """
                    COUNT_IF(
                        lower(CAST(source AS VARCHAR)) = 'logon'
                        AND lower(CAST(activity AS VARCHAR)) LIKE '%logon%'
                    ) AS logon_login_count
                    """,
                    """
                    COUNT_IF(
                        lower(CAST(source AS VARCHAR)) = 'logon'
                        AND lower(CAST(activity AS VARCHAR)) LIKE '%logoff%'
                    ) AS logon_logoff_count
                    """,
                    """
                    COUNT_IF(
                        lower(CAST(source AS VARCHAR)) = 'device'
                        AND lower(CAST(activity AS VARCHAR)) LIKE '%connect%'
                    ) AS device_connect_count
                    """,
                    """
                    COUNT_IF(
                        lower(CAST(source AS VARCHAR)) = 'device'
                        AND lower(CAST(activity AS VARCHAR)) LIKE '%disconnect%'
                    ) AS device_disconnect_count
                    """,
                ]
            )

        if "url" in corrected_columns:

            expressions.extend(
                [
                    """
                    COUNT(DISTINCT CASE
                        WHEN lower(CAST(source AS VARCHAR)) = 'http'
                        THEN split_part(
                            split_part(CAST(url AS VARCHAR), '/', 3),
                            ':',
                            1
                        )
                    END) AS http_unique_hosts
                    """,
                    """
                    COUNT_IF(
                        lower(CAST(source AS VARCHAR)) = 'http'
                        AND lower(CAST(url AS VARCHAR)) LIKE 'https%'
                    ) AS http_https_count
                    """,
                ]
            )

        if "size" in corrected_columns:

            expressions.extend(
                [
                    """
                    AVG(
                        CASE WHEN lower(CAST(source AS VARCHAR)) = 'email'
                        THEN try_cast(size AS DOUBLE) END
                    ) AS email_avg_size
                    """,
                    """
                    MAX(
                        CASE WHEN lower(CAST(source AS VARCHAR)) = 'email'
                        THEN try_cast(size AS DOUBLE) END
                    ) AS email_max_size
                    """,
                ]
            )

        if "attachments" in corrected_columns:

            expressions.append(
                """
                SUM(
                    CASE WHEN lower(CAST(source AS VARCHAR)) = 'email'
                    THEN COALESCE(try_cast(attachments AS DOUBLE), 0)
                    ELSE 0 END
                ) AS email_attachments_sum
                """
            )

        if "filename" in corrected_columns:

            expressions.append(
                """
                COUNT(DISTINCT CASE
                    WHEN lower(CAST(source AS VARCHAR)) = 'file'
                    THEN lower(
                        reverse(
                            split_part(
                                reverse(CAST(filename AS VARCHAR)),
                                '.',
                                1
                            )
                        )
                    )
                END) AS file_unique_extensions
                """
            )

        ldap_candidates = [
            "role",
            "business_unit",
            "functional_unit",
            "department",
            "team",
            "supervisor",
        ]

        ldap_columns = []

        for name in ldap_candidates:

            if name in corrected_columns:

                ldap_columns.append(name)

                expressions.append(
                    "ANY_VALUE(CAST("
                    + quote_identifier(name)
                    + " AS VARCHAR)) AS "
                    + quote_identifier("ldap_" + name)
                )

        feature_sql = ",\n".join(expressions)

        con.execute(
            """
            CREATE TABLE user_day AS
            SELECT
                CAST(event_user AS VARCHAR) AS user_id,
                CAST(timestamp AS DATE) AS event_date,
                """ + feature_sql + """
            FROM corrected_events
            WHERE event_user IS NOT NULL
              AND timestamp IS NOT NULL
            GROUP BY
                CAST(event_user AS VARCHAR),
                CAST(timestamp AS DATE)
            """
        )

        user_day_count = con.execute(
            "SELECT COUNT(*) FROM user_day"
        ).fetchone()[0]

        log(f"User-day rows: {user_day_count:,}")

        # ----------------------------------------------------
        # 9. Save user-day and modality tables
        # ----------------------------------------------------

        con.execute(
            """
            COPY user_day
            TO """ + quote_sql(features_dir / "user_day.parquet") + """
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        user_day_columns = set(
            get_columns(con, "SELECT * FROM user_day")
        )

        modality_columns = {
            "logon": [
                "logon_events",
                "logon_login_count",
                "logon_logoff_count",
            ],
            "device": [
                "device_events",
                "device_connect_count",
                "device_disconnect_count",
            ],
            "http": [
                "http_events",
                "http_unique_hosts",
                "http_https_count",
            ],
            "email": [
                "email_events",
                "email_avg_size",
                "email_max_size",
                "email_attachments_sum",
            ],
            "file": [
                "file_events",
                "file_unique_extensions",
            ],
        }

        for modality, requested in modality_columns.items():

            selected = [
                name for name in requested
                if name in user_day_columns
            ]

            columns = [
                "user_id",
                "event_date",
                *selected,
                "incident_label",
                "observable_label",
            ]

            select_sql = ", ".join(
                quote_identifier(name)
                for name in columns
            )

            con.execute(
                """
                COPY (
                    SELECT """ + select_sql + """
                    FROM user_day
                )
                TO """ + quote_sql(
                    features_dir / f"{modality}.parquet"
                ) + """
                (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )

        # ----------------------------------------------------
        # 10. Temporal split
        # ----------------------------------------------------

        log("Creating chronological temporal split...")

        dates = [
            row[0]
            for row in con.execute(
                """
                SELECT DISTINCT event_date
                FROM user_day
                ORDER BY event_date
                """
            ).fetchall()
        ]

        if len(dates) < 10:
            raise RuntimeError(
                "Недостаточно уникальных дат для temporal split."
            )

        train_index = int(len(dates) * 0.70)
        validation_index = int(len(dates) * 0.85)

        train_end = dates[train_index - 1]
        validation_end = dates[validation_index - 1]
        test_start = dates[validation_index]

        con.execute(
            """
            CREATE TABLE user_day_with_split AS
            SELECT
                *,
                CASE
                    WHEN event_date <= DATE """ + quote_sql(train_end) + """
                    THEN 'train'
                    WHEN event_date <= DATE """ + quote_sql(validation_end) + """
                    THEN 'validation'
                    ELSE 'test'
                END AS split
            FROM user_day
            """
        )

        con.execute(
            """
            COPY user_day_with_split
            TO """ + quote_sql(
                features_dir / "user_day_with_split.parquet"
            ) + """
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        split_rows = con.execute(
            """
            SELECT
                split,
                COUNT(*) AS rows,
                MIN(event_date) AS min_date,
                MAX(event_date) AS max_date,
                SUM(incident_label) AS incident_positive_rows,
                SUM(observable_label) AS observable_positive_rows
            FROM user_day_with_split
            GROUP BY split
            ORDER BY
                CASE split
                    WHEN 'train' THEN 1
                    WHEN 'validation' THEN 2
                    ELSE 3
                END
            """
        ).fetchall()

        split_report = {
            "strategy": "global_chronological",
            "unit": "user_day",
            "ratios": {
                "train": 0.70,
                "validation": 0.15,
                "test": 0.15,
            },
            "number_of_unique_dates": len(dates),
            "train_end": str(train_end),
            "validation_end": str(validation_end),
            "test_start": str(test_start),
            "splits": [
                {
                    "split": row[0],
                    "rows": row[1],
                    "min_date": str(row[2]),
                    "max_date": str(row[3]),
                    "incident_positive_rows": row[4],
                    "observable_positive_rows": row[5],
                }
                for row in split_rows
            ],
            "warning": (
                "Глобальное временное разбиение может разделять "
                "длительные инциденты между выборками."
            ),
        }

        write_json(
            splits_dir / "temporal_split.json",
            split_report,
        )

        # ----------------------------------------------------
        # 11. Feature metadata
        # ----------------------------------------------------

        excluded_features = {
            "user_id",
            "event_date",
            "incident_label",
            "observable_label",
            "scenario",
            "incident_user",
            "observable_detail_file",
            "observable_detail_line",
            "observable_detail_user",
            "event_user_differs_from_incident_user",
            "split",
        }

        feature_columns = [
            name
            for name in get_columns(
                con,
                "SELECT * FROM user_day",
            )
            if name not in excluded_features
        ]

        feature_metadata = {
            "dataset": "CERT r4.2",
            "analysis_unit": "user × calendar day",
            "feature_columns": feature_columns,
            "excluded_columns": sorted(excluded_features),
            "ldap_columns": [
                "ldap_" + name for name in ldap_columns
            ],
            "labels": {
                "incident_label": (
                    "Inherited coarse incident-associated label."
                ),
                "observable_label": (
                    "User-day contains at least one matched "
                    "observable event."
                ),
            },
            "notes": [
                "Labels must not be model input features.",
                "User identifiers must not be model input features.",
                "Fit preprocessing on training data only.",
                "Psychometric variables are excluded.",
                "LDAP categorical variables require encoding.",
                "Only user-days with recorded events are included.",
                "Missing observable labels do not prove normality.",
            ],
        }

        write_json(
            features_dir / "feature_columns.json",
            feature_metadata,
        )

        # ----------------------------------------------------
        # 12. Final report
        # ----------------------------------------------------

        source_counts = con.execute(
            """
            SELECT
                lower(CAST(source AS VARCHAR)),
                COUNT(*)
            FROM corrected_events
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchall()

        report = {
            "dataset": "CERT r4.2",
            "input_events": str(EVENTS_DIR),
            "observable_matching": str(observable_path),
            "output": str(OUTPUT_DIR),
            "counts": {
                "source_events": total_events,
                "corrected_events": corrected_count,
                "observable_records": observable_count,
                "matched_observable_records": matched_count,
                "matched_unique_keys": matched_unique,
                "incident_detail_files": incident_count,
                "alternate_account_events": alternate_count,
                "user_day_rows": user_day_count,
            },
            "source_counts": {
                row[0]: row[1]
                for row in source_counts
            },
            "features": feature_columns,
            "ldap_columns": ldap_columns,
            "temporal_split": split_report,
            "warnings": [
                "Incident labels are coarse and do not mean every event is malicious.",
                "Observable labels identify detail-file matches, not necessarily all malicious events.",
                "No observable label does not imply normal behavior.",
                "Temporal split may divide long incidents between partitions.",
                "User-day data is sparse and contains only days with events.",
                "Preprocessing must be fitted on training data only.",
            ],
        }

        write_json(
            reports_dir / "preparation_report.json",
            report,
        )

        log("Preparation completed successfully.")
        log(f"Corrected events: {corrected_count:,}")
        log(f"Observable events: {corrected_observable:,}")
        log(f"Alternate-account events: {corrected_alternate:,}")
        log(f"User-day rows: {user_day_count:,}")
        log(f"Feature columns: {len(feature_columns)}")
        log(f"Output: {OUTPUT_DIR}")

    finally:
        con.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"ERROR: {error}")
        raise
