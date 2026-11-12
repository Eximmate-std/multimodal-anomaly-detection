
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = PROJECT_ROOT / "reports" / "cert_audit"

MATCHING_FILE = AUDIT_DIR / "observable_matching.csv"
INTERVALS_FILE = AUDIT_DIR / "ground_truth_intervals.csv"

OUTPUT_SUMMARY = AUDIT_DIR / "ground_truth_validation_summary.md"
OUTPUT_SCENARIOS = AUDIT_DIR / "ground_truth_validation_by_scenario.csv"
OUTPUT_EXCEPTIONS = AUDIT_DIR / "ground_truth_validation_exceptions.csv"


# ============================================================
# Helpers
# ============================================================

def normalize_text(series: pd.Series) -> pd.Series:
    """Normalize text values for comparisons."""
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """
    Convert a DataFrame to a Markdown table.

    This implementation does not require the optional
    'tabulate' package.
    """
    if df.empty:
        return "_No data._"

    columns = [str(column) for column in df.columns]

    def format_value(value: object) -> str:
        if pd.isna(value):
            return ""

        return (
            str(value)
            .replace("|", "\\|")
            .replace("\n", " ")
            .replace("\r", " ")
        )

    rows = [
        [format_value(value) for value in row]
        for row in df.itertuples(index=False, name=None)
    ]

    widths = [
        max(
            len(columns[i]),
            max((len(row[i]) for row in rows), default=0),
        )
        for i in range(len(columns))
    ]

    def format_row(row: list[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[i])
            for i, value in enumerate(row)
        ) + " |"

    header = format_row(columns)

    separator = "| " + " | ".join(
        "-" * width for width in widths
    ) + " |"

    body = "\n".join(format_row(row) for row in rows)

    return "\n".join([header, separator, body])


def require_columns(
    dataframe: pd.DataFrame,
    required: set[str],
    filename: str,
) -> None:
    """Check that all required columns exist."""
    missing = required - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing required columns: "
            f"{', '.join(sorted(missing))}"
        )


def parse_cert_datetime(series: pd.Series) -> pd.Series:
    """
    Parse CERT timestamps.

    The audit files use month/day/year HH:MM:SS.
    """
    return pd.to_datetime(
        series,
        format="%m/%d/%Y %H:%M:%S",
        errors="coerce",
    )


# ============================================================
# Main analysis
# ============================================================

def main() -> None:
    print("=" * 68)
    print("CERT r4.2 — GROUND TRUTH VALIDATION")
    print("=" * 68)

    # --------------------------------------------------------
    # 1. Check input files
    # --------------------------------------------------------

    for path in (MATCHING_FILE, INTERVALS_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    print("\n[1/5] Reading audit reports...")

    matches = pd.read_csv(
        MATCHING_FILE,
        dtype=str,
        keep_default_na=False,
    )

    intervals = pd.read_csv(
        INTERVALS_FILE,
        dtype=str,
        keep_default_na=False,
    )

    print(f"      Observable records: {len(matches):,}")
    print(f"      Incident intervals: {len(intervals):,}")

    require_columns(
        matches,
        {
            "source",
            "event_id",
            "matched",
            "scenario",
            "incident_user",
            "detail_user",
            "source_user",
            "detail_pc",
            "source_pc",
            "detail_timestamp",
            "source_timestamp",
            "metadata_mismatches",
        },
        MATCHING_FILE.name,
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

    # --------------------------------------------------------
    # 2. Parse timestamps
    # --------------------------------------------------------

    print("\n[2/5] Parsing timestamps...")

    matches["source_timestamp_parsed"] = parse_cert_datetime(
        matches["source_timestamp"]
    )

    matches["detail_timestamp_parsed"] = parse_cert_datetime(
        matches["detail_timestamp"]
    )

    intervals["start_parsed"] = parse_cert_datetime(
        intervals["start"]
    )

    intervals["end_parsed"] = parse_cert_datetime(
        intervals["end"]
    )

    # --------------------------------------------------------
    # 3. Prepare join keys
    # --------------------------------------------------------

    print("\n[3/5] Matching events to incident intervals...")

    matches["scenario_key"] = normalize_text(
        matches["scenario"]
    )

    matches["incident_user_key"] = normalize_text(
        matches["incident_user"]
    )

    intervals["scenario_key"] = normalize_text(
        intervals["scenario"]
    )

    intervals["incident_user_key"] = normalize_text(
        intervals["user"]
    )

    # A single scenario/user pair should identify one incident.
    duplicate_intervals = intervals.duplicated(
        subset=["scenario_key", "incident_user_key"],
        keep=False,
    )

    if duplicate_intervals.any():
        duplicates = intervals.loc[
            duplicate_intervals,
            ["scenario", "user", "start", "end"],
        ]

        raise ValueError(
            "Multiple intervals found for the same "
            "scenario/user pair. The current many-to-one "
            "matching strategy is not valid.\n"
            + duplicates.to_string(index=False)
        )

    data = matches.merge(
        intervals[
            [
                "scenario_key",
                "incident_user_key",
                "start_parsed",
                "end_parsed",
            ]
        ],
        on=["scenario_key", "incident_user_key"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    data["incident_interval_found"] = data["_merge"].eq("both")

    # --------------------------------------------------------
    # 4. Compare event metadata
    # --------------------------------------------------------

    print("\n[4/5] Checking metadata consistency...")

    # This is an analytical characteristic, not an error:
    # an event can be performed under another user's account.
    data["event_user_differs_from_incident_user"] = (
        normalize_text(data["detail_user"])
        != normalize_text(data["incident_user"])
    )

    # Compare detailed observable records with original source rows.
    data["detail_source_user_mismatch"] = (
        normalize_text(data["detail_user"])
        != normalize_text(data["source_user"])
    )

    data["detail_source_pc_mismatch"] = (
        normalize_text(data["detail_pc"])
        != normalize_text(data["source_pc"])
    )

    data["timestamp_parse_error"] = (
        data["source_timestamp_parsed"].isna()
        | data["detail_timestamp_parsed"].isna()
    )

    data["detail_source_timestamp_mismatch"] = (
        data["source_timestamp_parsed"]
        != data["detail_timestamp_parsed"]
    )

    # Check that the observable event timestamp is inside
    # the interval of its associated incident.
    data["outside_incident_interval"] = (
        data["incident_interval_found"]
        & data["source_timestamp_parsed"].notna()
        & (
            (data["source_timestamp_parsed"] < data["start_parsed"])
            | (data["source_timestamp_parsed"] > data["end_parsed"])
        )
    )

    # --------------------------------------------------------
    # 5. Scenario-level statistics
    # --------------------------------------------------------

    print("\n[5/5] Building reports...")

    scenario_rows = []

    for scenario, group in data.groupby(
        "scenario_key",
        sort=True,
        dropna=False,
    ):
        scenario_rows.append(
            {
                "scenario": scenario,
                "observable_records": len(group),
                "distinct_incident_users": (
                    group["incident_user_key"].nunique()
                ),
                "distinct_event_users": (
                    group["detail_user"].nunique()
                ),
                "events_by_other_accounts": int(
                    group["event_user_differs_from_incident_user"].sum()
                ),
                "detail_source_user_mismatches": int(
                    group["detail_source_user_mismatch"].sum()
                ),
                "detail_source_pc_mismatches": int(
                    group["detail_source_pc_mismatch"].sum()
                ),
                "timestamp_parse_errors": int(
                    group["timestamp_parse_error"].sum()
                ),
                "detail_source_timestamp_mismatches": int(
                    group["detail_source_timestamp_mismatch"].sum()
                ),
                "events_outside_incident_interval": int(
                    group["outside_incident_interval"].sum()
                ),
                "events_without_interval": int(
                    (~group["incident_interval_found"]).sum()
                ),
            }
        )

    scenario_summary = pd.DataFrame(scenario_rows)

    scenario_summary.to_csv(
        OUTPUT_SCENARIOS,
        index=False,
    )

    # --------------------------------------------------------
    # 6. Exceptions
    # --------------------------------------------------------

    exception_mask = (
        data["detail_source_user_mismatch"]
        | data["detail_source_pc_mismatch"]
        | data["timestamp_parse_error"]
        | data["detail_source_timestamp_mismatch"]
        | data["outside_incident_interval"]
        | (~data["incident_interval_found"])
    )

    exceptions = data.loc[exception_mask].copy()

    exception_columns = [
        "source",
        "event_id",
        "matched",
        "scenario",
        "incident_user",
        "detail_user",
        "source_user",
        "detail_pc",
        "source_pc",
        "detail_timestamp",
        "source_timestamp",
        "start_parsed",
        "end_parsed",
        "metadata_mismatches",
        "incident_interval_found",
        "outside_incident_interval",
    ]

    exceptions[exception_columns].to_csv(
        OUTPUT_EXCEPTIONS,
        index=False,
    )

    # --------------------------------------------------------
    # 7. Overall statistics
    # --------------------------------------------------------

    total = len(data)

    matched_count = int(
        normalize_text(data["matched"]).eq("true").sum()
    )

    metrics = {
        "Observable records": total,
        "Matched records": matched_count,
        "Events attributed to another account": int(
            data["event_user_differs_from_incident_user"].sum()
        ),
        "Detail/source user mismatches": int(
            data["detail_source_user_mismatch"].sum()
        ),
        "Detail/source PC mismatches": int(
            data["detail_source_pc_mismatch"].sum()
        ),
        "Timestamp parsing errors": int(
            data["timestamp_parse_error"].sum()
        ),
        "Detail/source timestamp mismatches": int(
            data["detail_source_timestamp_mismatch"].sum()
        ),
        "Events outside incident intervals": int(
            data["outside_incident_interval"].sum()
        ),
        "Events without matching incident interval": int(
            (~data["incident_interval_found"]).sum()
        ),
    }

    # --------------------------------------------------------
    # 8. Write Markdown summary
    # --------------------------------------------------------

    report = [
        "# CERT r4.2 — Ground Truth Validation",
        "",
        "## Overall results",
        "",
    ]

    for name, value in metrics.items():
        report.append(f"- {name}: **{value:,}**")

    report.extend(
        [
            "",
            "## Results by scenario",
            "",
            dataframe_to_markdown(scenario_summary),
            "",
            "## Interpretation notes",
            "",
            "- Events attributed to another account are not "
            "automatically metadata mismatches.",
            "- Detail/source mismatches indicate disagreement "
            "between the observable file and the original source CSV.",
            "- Events outside incident intervals require manual "
            "inspection before choosing a labeling strategy.",
            "- Events inside an incident interval are not "
            "automatically malicious.",
            "- This report does not assign new anomaly labels.",
            "",
        ]
    )

    OUTPUT_SUMMARY.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 9. Console output
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("GROUND TRUTH VALIDATION COMPLETED")
    print("=" * 68)

    print("\nOverall results:")

    for name, value in metrics.items():
        print(f"  {name}: {value:,}")

    print("\nResults by scenario:")

    if scenario_summary.empty:
        print("  No scenario data found.")
    else:
        print(scenario_summary.to_string(index=False))

    print("\nSaved reports:")
    print(f"  {OUTPUT_SUMMARY}")
    print(f"  {OUTPUT_SCENARIOS}")
    print(f"  {OUTPUT_EXCEPTIONS}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
