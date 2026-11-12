
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    print(
        "ERROR: pyarrow is required. Install it with:\n"
        "    uv add pyarrow",
        file=sys.stderr,
    )
    raise


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CERT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "cert"
    / "r4.2"
)

RAW_DIR = CERT_ROOT / "extracted" / "r4.2"
LDAP_DIR = RAW_DIR / "LDAP"

AUDIT_DIR = PROJECT_ROOT / "reports" / "cert_audit"

MATCHING_FILE = AUDIT_DIR / "observable_matching.csv"
INTERVALS_FILE = AUDIT_DIR / "ground_truth_intervals.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cert_r4.2"
)

EVENTS_DIR = OUTPUT_DIR / "events"
MANIFEST_FILE = OUTPUT_DIR / "manifest.json"

CHUNK_SIZE = 250_000

SOURCES = [
    "logon",
    "device",
    "http",
    "email",
    "file",
]

# Source-specific fields.
PAYLOAD_COLUMNS = [
    "activity",
    "url",
    "content",
    "to",
    "cc",
    "bcc",
    "from",
    "size",
    "attachments",
    "filename",
]

# LDAP attributes.
LDAP_COLUMNS = [
    "employee_name",
    "email",
    "role",
    "business_unit",
    "functional_unit",
    "department",
    "team",
    "supervisor",
]

# All columns in the final event table.
STRING_COLUMNS = [
    "source",
    "event_id",
    "event_user",
    "pc",
    "scenario",
    "incident_user",
    "observable_detail_file",
    "observable_detail_line",
    "observable_detail_user",
    "ldap_employee_name",
    "ldap_email",
    "ldap_role",
    "ldap_business_unit",
    "ldap_functional_unit",
    "ldap_department",
    "ldap_team",
    "ldap_supervisor",
    *PAYLOAD_COLUMNS,
]

OUTPUT_COLUMNS = [
    "timestamp",
    "source",
    "event_id",
    "event_user",
    "pc",
    "incident_label",
    "observable_label",
    "scenario",
    "incident_user",
    "observable_detail_file",
    "observable_detail_line",
    "observable_detail_user",
    "event_user_differs_from_incident_user",
    *PAYLOAD_COLUMNS,
    "ldap_snapshot_date",
    *[f"ldap_{column}" for column in LDAP_COLUMNS],
]


# ============================================================
# 2. Utility functions
# ============================================================

def check_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")


def normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
    )


def parse_cert_datetime(series: pd.Series) -> pd.Series:
    """
    CERT r4.2 timestamps use:
        MM/DD/YYYY HH:MM:SS
    """
    return pd.to_datetime(
        series,
        format="%m/%d/%Y %H:%M:%S",
        errors="coerce",
    )


def require_columns(
    dataframe: pd.DataFrame,
    required: set[str],
    filename: str,
) -> None:
    missing = required - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing columns: "
            f"{', '.join(sorted(missing))}"
        )


def make_output_schema() -> pa.Schema:
    """Create a stable Arrow schema for every source."""

    fields = [
        pa.field("timestamp", pa.timestamp("ns")),
    ]

    for column in STRING_COLUMNS:
        fields.append(pa.field(column, pa.string()))

    fields.extend(
        [
            pa.field("incident_label", pa.int8()),
            pa.field("observable_label", pa.int8()),
            pa.field(
                "event_user_differs_from_incident_user",
                pa.int8(),
            ),
            pa.field("ldap_snapshot_date", pa.timestamp("ns")),
        ]
    )

    # Keep the exact order specified in OUTPUT_COLUMNS.
    schema_fields = {
        field.name: field
        for field in fields
    }

    return pa.schema(
        [schema_fields[column] for column in OUTPUT_COLUMNS]
    )


OUTPUT_SCHEMA = make_output_schema()


def prepare_output_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Cast all columns to the stable output types."""

    for column in OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA

    df = df[OUTPUT_COLUMNS].copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    df["ldap_snapshot_date"] = pd.to_datetime(
        df["ldap_snapshot_date"],
        errors="coerce",
    )

    integer_columns = [
        "incident_label",
        "observable_label",
        "event_user_differs_from_incident_user",
    ]

    for column in integer_columns:
        df[column] = (
            pd.to_numeric(df[column], errors="coerce")
            .fillna(0)
            .astype("int8")
        )

    for column in STRING_COLUMNS:
        df[column] = (
            df[column]
            .replace("", pd.NA)
            .astype("string")
        )

    return df


# ============================================================
# 3. Load observable ground truth
# ============================================================

def load_observable_mapping() -> pd.DataFrame:
    """
    Load event-level observable labels.

    The matching key is:
        source + event_id

    A source/event pair must identify at most one
    incident in the observable mapping.
    """

    print("\n[1/6] Loading observable ground truth...")

    check_file(MATCHING_FILE)

    mapping = pd.read_csv(
        MATCHING_FILE,
        dtype=str,
        keep_default_na=False,
    )

    require_columns(
        mapping,
        {
            "source",
            "event_id",
            "matched",
            "scenario",
            "incident_user",
            "detail_file",
            "detail_line",
            "detail_user",
        },
        MATCHING_FILE.name,
    )

    mapping["source"] = normalize_text(mapping["source"])
    mapping["event_id"] = normalize_text(mapping["event_id"])

    mapping["matched"] = (
        normalize_text(mapping["matched"])
        .str.lower()
    )

    if not mapping["matched"].eq("true").all():
        bad_count = int(
            (~mapping["matched"].eq("true")).sum()
        )
        raise ValueError(
            f"Observable mapping contains {bad_count} "
            "records with matched != True."
        )

    mapping_columns = [
        "source",
        "event_id",
        "scenario",
        "incident_user",
        "detail_file",
        "detail_line",
        "detail_user",
    ]

    mapping = mapping[mapping_columns].copy()

    # Check whether one source/event ID is assigned
    # to multiple incidents or detail records.
    duplicate_keys = mapping.duplicated(
        subset=["source", "event_id"],
        keep=False,
    )

    if duplicate_keys.any():
        duplicates = mapping.loc[
            duplicate_keys
        ].sort_values(["source", "event_id"])

        conflicting = (
            duplicates.groupby(["source", "event_id"])
            .agg(
                scenarios=("scenario", "nunique"),
                incident_users=("incident_user", "nunique"),
                detail_files=("detail_file", "nunique"),
            )
        )

        conflicting = conflicting[
            (conflicting["scenarios"] > 1)
            | (conflicting["incident_users"] > 1)
            | (conflicting["detail_files"] > 1)
        ]

        if not conflicting.empty:
            raise ValueError(
                "Conflicting observable mappings found:\n"
                + conflicting.to_string()
            )

        # Identical repeated mappings do not add information.
        mapping = mapping.drop_duplicates(
            subset=["source", "event_id"],
            keep="first",
        )

    print(f"      Observable records: {len(mapping):,}")
    print(
        "      Unique source/event keys: "
        f"{mapping[['source', 'event_id']].drop_duplicates().shape[0]:,}"
    )

    return mapping


# ============================================================
# 4. Load incident intervals
# ============================================================

def load_incident_intervals() -> pd.DataFrame:
    """
    Load incident intervals.

    These intervals are used only as coarse contextual labels.
    They do not imply that every event inside an interval
    is malicious.
    """

    print("\n[2/6] Loading incident intervals...")

    check_file(INTERVALS_FILE)

    intervals = pd.read_csv(
        INTERVALS_FILE,
        dtype=str,
        keep_default_na=False,
    )

    require_columns(
        intervals,
        {
            "scenario",
            "user",
            "start",
            "end",
        },
        INTERVALS_FILE.name,
    )

    intervals["scenario"] = normalize_text(
        intervals["scenario"]
    )

    intervals["user"] = normalize_text(
        intervals["user"]
    )

    intervals["start"] = parse_cert_datetime(
        intervals["start"]
    )

    intervals["end"] = parse_cert_datetime(
        intervals["end"]
    )

    if intervals[["start", "end"]].isna().any().any():
        raise ValueError(
            "Invalid start/end timestamps in incident intervals."
        )

    if (intervals["end"] < intervals["start"]).any():
        raise ValueError(
            "Some incident intervals have end < start."
        )

    intervals = intervals.sort_values(
        ["user", "start"]
    ).reset_index(drop=True)

    # Check overlapping intervals for the same user.
    # The current event-to-incident mapping assumes that
    # one account cannot belong to two simultaneous incidents.
    for user, group in intervals.groupby("user"):
        group = group.sort_values("start")

        starts = group["start"].tolist()
        ends = group["end"].tolist()

        for i in range(1, len(group)):
            if starts[i] <= ends[i - 1]:
                raise ValueError(
                    "Overlapping incident intervals found "
                    f"for user {user}:\n"
                    + group[
                        ["scenario", "user", "start", "end"]
                    ].to_string(index=False)
                )

    print(f"      Incident intervals: {len(intervals):,}")
    print(
        "      Unique incident users: "
        f"{intervals['user'].nunique():,}"
    )

    return intervals


# ============================================================
# 5. Prepare fast interval lookup
# ============================================================

def build_interval_index(
    intervals: pd.DataFrame,
) -> dict:
    """
    Build a per-user interval index.

    This avoids repeatedly joining millions of events
    against all 70 incident intervals.
    """

    index = {}

    for user, group in intervals.groupby("user"):
        group = group.sort_values("start")

        index[user] = {
            "starts": group["start"].astype("int64").to_numpy(),
            "ends": group["end"].astype("int64").to_numpy(),
            "scenarios": group["scenario"].astype(str).to_numpy(),
        }

    return index


def assign_incident_context(
    df: pd.DataFrame,
    interval_index: dict,
) -> None:
    """
    Assign coarse incident context.

    An event is assigned to an incident interval if:
        event_user == incident user
        AND start <= timestamp <= end

    Observable events are handled separately and may belong
    to an incident even if event_user != incident_user.
    """

    count = len(df)

    incident_labels = np.zeros(count, dtype=np.int8)
    incident_scenarios = np.full(count, "", dtype=object)
    incident_users = np.full(count, "", dtype=object)

    # Work with positional indices.
    for user, positions in df.groupby(
        "event_user",
        sort=False,
    ).indices.items():

        user = str(user)

        if user not in interval_index:
            continue

        info = interval_index[user]

        timestamps = (
            df.iloc[positions]["timestamp"]
            .astype("int64")
            .to_numpy()
        )

        candidate = np.searchsorted(
            info["starts"],
            timestamps,
            side="right",
        ) - 1

        valid = candidate >= 0

        valid_positions = np.flatnonzero(valid)

        if len(valid_positions):
            valid[valid_positions] &= (
                timestamps[valid_positions]
                <= info["ends"][candidate[valid_positions]]
            )

        if not valid.any():
            continue

        matched_positions = np.asarray(positions)[valid]
        matched_candidates = candidate[valid]

        incident_labels[matched_positions] = 1
        incident_users[matched_positions] = user

        incident_scenarios[matched_positions] = (
            info["scenarios"][matched_candidates]
        )

    df["incident_label"] = incident_labels
    df["scenario"] = incident_scenarios
    df["incident_user"] = incident_users


# ============================================================
# 6. Load LDAP snapshots
# ============================================================

def load_ldap() -> pd.DataFrame:
    """
    Load all monthly LDAP snapshots.

    The snapshot date is taken from the filename:
        YYYY-MM.csv

    Events are later joined to the latest snapshot
    whose date is not after the event timestamp.
    """

    print("\n[3/6] Loading LDAP snapshots...")

    if not LDAP_DIR.exists():
        raise FileNotFoundError(
            f"LDAP directory not found: {LDAP_DIR}"
        )

    files = sorted(LDAP_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No LDAP CSV files found in {LDAP_DIR}"
        )

    frames = []

    for path in files:
        try:
            snapshot_date = pd.to_datetime(
                path.stem + "-01",
                format="%Y-%m-%d",
            )
        except ValueError as exc:
            raise ValueError(
                f"Unexpected LDAP filename: {path.name}"
            ) from exc

        ldap = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
        )

        require_columns(
            ldap,
            {
                "user_id",
                *LDAP_COLUMNS,
            },
            path.name,
        )

        ldap = ldap[
            ["user_id", *LDAP_COLUMNS]
        ].copy()

        ldap["user_id"] = normalize_text(
            ldap["user_id"]
        )

        ldap["snapshot_date"] = snapshot_date

        frames.append(ldap)

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    duplicate_keys = result.duplicated(
        subset=["user_id", "snapshot_date"],
        keep=False,
    )

    if duplicate_keys.any():
        raise ValueError(
            "Duplicate user records in LDAP snapshots:\n"
            + result.loc[
                duplicate_keys,
                ["user_id", "snapshot_date"],
            ].to_string(index=False)
        )

    result = result.sort_values(
        ["snapshot_date", "user_id"]
    ).reset_index(drop=True)

    print(f"      LDAP snapshots: {len(files)}")
    print(f"      LDAP records: {len(result):,}")
    print(f"      LDAP users: {result['user_id'].nunique():,}")

    return result


def attach_ldap(
    df: pd.DataFrame,
    ldap: pd.DataFrame,
) -> pd.DataFrame:
    """
    Perform a backward as-of join.

    For each event, select the latest LDAP snapshot
    not later than the event timestamp.

    The join is performed using event_user.
    """

    df = df.copy()
    df["_row_order"] = np.arange(len(df))

    ldap_for_join = ldap.rename(
        columns={
            column: f"ldap_{column}"
            for column in LDAP_COLUMNS
        }
    ).rename(
        columns={
            "user_id": "_ldap_user",
            "snapshot_date": "ldap_snapshot_date",
        }
    )

    valid = df["timestamp"].notna()

    valid_df = df.loc[valid].copy()
    invalid_df = df.loc[~valid].copy()

    if not valid_df.empty:
        valid_df = valid_df.sort_values("timestamp")

        ldap_for_join = ldap_for_join.sort_values(
            "ldap_snapshot_date"
        )

        valid_df = pd.merge_asof(
            valid_df,
            ldap_for_join,
            left_on="timestamp",
            right_on="ldap_snapshot_date",
            left_by="event_user",
            right_by="_ldap_user",
            direction="backward",
            allow_exact_matches=True,
        )

        valid_df = valid_df.drop(
            columns=["_ldap_user"],
            errors="ignore",
        )

    # Invalid timestamps cannot receive an as-of snapshot.
    for column in [
        "_ldap_user",
        "ldap_snapshot_date",
        *[f"ldap_{name}" for name in LDAP_COLUMNS],
    ]:
        if column not in invalid_df.columns:
            invalid_df[column] = pd.NA

    result = pd.concat(
        [valid_df, invalid_df],
        ignore_index=True,
    )

    result = result.sort_values(
        "_row_order"
    ).drop(
        columns=["_row_order"]
    )

    return result


# ============================================================
# 7. Prepare one source chunk
# ============================================================


def prepare_chunk(
    raw_chunk: pd.DataFrame,
    source: str,
    observable_mapping: pd.DataFrame,
    interval_index: dict,
    ldap: pd.DataFrame,
) -> pd.DataFrame:
    """Convert one raw CSV chunk to the unified event schema."""

    raw_chunk = raw_chunk.copy()

    require_columns(
        raw_chunk,
        {"id", "date", "user", "pc"},
        f"{source}.csv",
    )

    raw_chunk = raw_chunk.rename(
        columns={
            "id": "event_id",
            "date": "timestamp",
            "user": "event_user",
        }
    )

    raw_chunk["source"] = source
    raw_chunk["event_id"] = normalize_text(raw_chunk["event_id"])
    raw_chunk["event_user"] = normalize_text(raw_chunk["event_user"])
    raw_chunk["pc"] = normalize_text(raw_chunk["pc"])
    raw_chunk["timestamp"] = parse_cert_datetime(raw_chunk["timestamp"])

    for column in PAYLOAD_COLUMNS:
        if column not in raw_chunk.columns:
            raw_chunk[column] = pd.NA

    # Preserve the observable mapping before interval assignment.
    mapping_columns = [
        "source",
        "event_id",
        "scenario",
        "incident_user",
        "detail_file",
        "detail_line",
        "detail_user",
    ]

    df = raw_chunk.merge(
        observable_mapping[mapping_columns],
        on=["source", "event_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    df["observable_label"] = (
        df["_merge"].eq("both").astype("int8")
    )

    df = df.drop(columns=["_merge"])

    df = df.rename(
        columns={
            "detail_file": "observable_detail_file",
            "detail_line": "observable_detail_line",
            "detail_user": "observable_detail_user",
            "scenario": "observable_scenario",
            "incident_user": "observable_incident_user",
        }
    )

    # Calculate interval-based context independently.
    assign_incident_context(df, interval_index)

    # Observable ground truth takes precedence.
    observable_mask = df["observable_label"].eq(1)

    df.loc[observable_mask, "scenario"] = (
        df.loc[observable_mask, "observable_scenario"]
    )

    df.loc[observable_mask, "incident_user"] = (
        df.loc[observable_mask, "observable_incident_user"]
    )

    df["incident_label"] = (
        df["incident_label"].astype("int8")
        | df["observable_label"]
    ).astype("int8")

    df["event_user_differs_from_incident_user"] = (
        normalize_text(df["event_user"])
        .ne(normalize_text(df["incident_user"]))
        .astype("int8")
    )

    df = attach_ldap(df, ldap)

    return prepare_output_frame(df)


# ============================================================
# 8. Process all source CSVs
# ============================================================

def process_source(
    source: str,
    observable_mapping: pd.DataFrame,
    interval_index: dict,
    ldap: pd.DataFrame,
) -> dict:
    """Process one source CSV in chunks."""

    source_file = RAW_DIR / f"{source}.csv"

    check_file(source_file)

    output_source_dir = EVENTS_DIR / f"source={source}"

    output_source_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove old output parts to avoid mixing different runs.
    for old_file in output_source_dir.glob("part-*.parquet"):
        old_file.unlink()

    print(f"\nProcessing {source}.csv")

    reader = pd.read_csv(
        source_file,
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
        encoding="utf-8",
        on_bad_lines="error",
    )

    total_rows = 0
    observable_rows = 0
    incident_rows = 0
    missing_ldap_rows = 0
    invalid_timestamp_rows = 0

    part_number = 0

    for raw_chunk in reader:
        prepared = prepare_chunk(
            raw_chunk=raw_chunk,
            source=source,
            observable_mapping=observable_mapping,
            interval_index=interval_index,
            ldap=ldap,
        )

        output_file = (
            output_source_dir
            / f"part-{part_number:05d}.parquet"
        )

        table = pa.Table.from_pandas(
            prepared,
            schema=OUTPUT_SCHEMA,
            preserve_index=False,
            safe=False,
        )

        pq.write_table(
            table,
            output_file,
            compression="snappy",
        )

        rows = len(prepared)

        total_rows += rows
        observable_rows += int(
            prepared["observable_label"].sum()
        )
        incident_rows += int(
            prepared["incident_label"].sum()
        )
        missing_ldap_rows += int(
            prepared["ldap_snapshot_date"].isna().sum()
        )
        invalid_timestamp_rows += int(
            prepared["timestamp"].isna().sum()
        )

        part_number += 1

        print(
            f"  Part {part_number:03d}: "
            f"{rows:,} rows | "
            f"total: {total_rows:,}"
        )

    result = {
        "source": source,
        "rows": total_rows,
        "observable_rows": observable_rows,
        "incident_rows": incident_rows,
        "missing_ldap_rows": missing_ldap_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "parts": part_number,
    }

    print(
        f"Completed {source}: "
        f"{total_rows:,} rows, "
        f"{observable_rows:,} observable, "
        f"{incident_rows:,} incident-associated"
    )

    return result


# ============================================================
# 9. Main
# ============================================================

def main() -> None:
    print("=" * 72)
    print("CERT r4.2 — EVENT DATASET BUILDER")
    print("=" * 72)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EVENTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    observable_mapping = load_observable_mapping()

    intervals = load_incident_intervals()

    interval_index = build_interval_index(
        intervals
    )

    ldap = load_ldap()

    print("\n[4/6] Preparing output schema...")
    print(f"      Output columns: {len(OUTPUT_COLUMNS)}")
    print(f"      Chunk size: {CHUNK_SIZE:,}")

    source_results = []

    print("\n[5/6] Processing source CSV files...")

    for source in SOURCES:
        result = process_source(
            source=source,
            observable_mapping=observable_mapping,
            interval_index=interval_index,
            ldap=ldap,
        )

        source_results.append(result)

    # --------------------------------------------------------
    # Build manifest
    # --------------------------------------------------------

    total_rows = sum(
        result["rows"]
        for result in source_results
    )

    total_observable = sum(
        result["observable_rows"]
        for result in source_results
    )

    total_incident = sum(
        result["incident_rows"]
        for result in source_results
    )

    total_missing_ldap = sum(
        result["missing_ldap_rows"]
        for result in source_results
    )

    total_invalid_timestamps = sum(
        result["invalid_timestamp_rows"]
        for result in source_results
    )

    manifest = {
        "dataset": "CERT r4.2",
        "format": "Parquet",
        "chunk_size": CHUNK_SIZE,
        "total_events": total_rows,
        "observable_events": total_observable,
        "incident_associated_events": total_incident,
        "events_without_ldap_snapshot": total_missing_ldap,
        "events_with_invalid_timestamp": total_invalid_timestamps,
        "sources": source_results,
        "output_columns": OUTPUT_COLUMNS,
        "label_semantics": {
            "observable_label": (
                "1 if source + event_id occurs in the "
                "detailed CERT observable ground truth."
            ),
            "incident_label": (
                "1 if event_user belongs to an incident interval, "
                "or if the event is explicitly listed in observable "
                "ground truth. This is a coarse contextual label, "
                "not proof that the event itself is malicious."
            ),
        },
        "ldap_join": (
            "Backward as-of join: latest monthly LDAP snapshot "
            "not later than event timestamp, matched by event_user."
        ),
    }

    MANIFEST_FILE.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n[6/6] Dataset preparation completed.")

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)

    print(f"Total events: {total_rows:,}")
    print(f"Observable events: {total_observable:,}")
    print(f"Incident-associated events: {total_incident:,}")
    print(f"Events without LDAP: {total_missing_ldap:,}")
    print(f"Invalid timestamps: {total_invalid_timestamps:,}")

    print("\nBy source:")

    for result in source_results:
        print(
            f"  {result['source']:8s} "
            f"{result['rows']:>12,} rows | "
            f"{result['observable_rows']:>6,} observable | "
            f"{result['incident_rows']:>10,} incident-associated"
        )

    print("\nOutput:")
    print(f"  Events: {EVENTS_DIR}")
    print(f"  Manifest: {MANIFEST_FILE}")

    print("\nIMPORTANT:")
    print(
        "  observable_label = detailed ground truth membership."
    )
    print(
        "  incident_label = coarse incident context, "
        "not an event-level maliciousness label."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
