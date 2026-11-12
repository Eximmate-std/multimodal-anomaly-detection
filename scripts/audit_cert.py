from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO


# =============================================================================
# CONFIGURATION
# =============================================================================

SOURCE_FILES = {
    "logon": "logon.csv",
    "device": "device.csv",
    "http": "http.csv",
    "email": "email.csv",
    "file": "file.csv",
}

DETAIL_TYPES = set(SOURCE_FILES)

SOURCE_REQUIRED_FIELDS = {
    "logon": {"id", "date", "user", "pc", "activity"},
    "device": {"id", "date", "user", "pc", "activity"},
    "http": {"id", "date", "user", "pc", "url", "content"},
    "email": {
        "id", "date", "user", "pc", "to", "cc", "bcc",
        "from", "size", "attachments", "content",
    },
    "file": {"id", "date", "user", "pc", "filename", "content"},
}

HEADER_ALIASES = {
    "dataset": {"dataset", "release", "version"},
    "scenario": {"scenario", "scenario_number"},
    "details": {"details", "detail", "filename", "file", "observables"},
    "user": {"user", "username", "user_id"},
    "start": {"start", "starttime", "start_time", "begin"},
    "end": {"end", "endtime", "end_time", "finish"},
}

DATE_RE = re.compile(
    r"^(\d{1,2})/(\d{1,2})/(\d{4}) "
    r"(\d{1,2}):(\d{1,2}):(\d{1,2})$"
)

MATCH_COLUMNS = [
    "source",
    "event_id",
    "matched",
    "scenario",
    "incident_user",
    "detail_file",
    "detail_line",
    "detail_user",
    "source_user",
    "detail_pc",
    "source_pc",
    "detail_timestamp",
    "source_timestamp",
    "metadata_mismatches",
]

WARNING_COLUMNS = [
    "type",
    "source",
    "path",
    "line",
    "scenario",
    "event_id",
    "details_reference",
    "message",
]

# Keep all warning counts, but store at most this many example rows.
# This prevents a damaged input file from consuming excessive RAM.
MAX_WARNING_EXAMPLES = 5000


# =============================================================================
# CSV, DATE AND GENERAL UTILITIES
# =============================================================================

def configure_csv() -> None:
    """Allow large CSV fields, including long email and HTTP content."""
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)


def normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.strip().lower())


def normalize_id(value: str) -> str:
    """
    Normalize event IDs from raw and detailed observable files.

    Removes whitespace and optional surrounding braces.
    Does not otherwise modify the identifier.
    """
    return value.strip().strip("{}").strip().lower()


def parse_datetime(value: str) -> datetime | None:
    """
    Fast parser for common CERT timestamps.

    The common CERT representation is:
        M/D/YYYY H:M:S

    ISO timestamps and less common formats use fallbacks.
    """
    value = value.strip()

    if not value:
        return None

    match = DATE_RE.match(value)

    if match:
        month, day, year, hour, minute, second = map(
            int, match.groups()
        )

        try:
            return datetime(
                year, month, day, hour, minute, second
            )
        except ValueError:
            return None

    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError:
        pass

    formats = (
        "%m/%d/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%Y %H:%M:%S.%f",
    )

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue

    return None


def comparable_datetime(value: datetime) -> datetime:
    """
    Return a timezone-naive value for comparison.

    CERT's common timestamps are timezone-naive. If an ISO timestamp
    contains a timezone, this function removes the timezone information
    rather than attempting to infer the timezone of the other record.

    Such comparisons should be interpreted cautiously.
    """
    return value.replace(tzinfo=None)


def read_header(path: Path) -> list[str]:
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
        errors="replace",
    ) as file:
        return next(csv.reader(file), [])


def make_writer(
    file: TextIO,
    columns: list[str],
) -> csv.DictWriter:
    writer = csv.DictWriter(
        file,
        fieldnames=columns,
        extrasaction="ignore",
    )
    writer.writeheader()
    return writer


def write_rows(
    path: Path,
    columns: list[str],
    rows: list[dict[str, Any]],
) -> None:
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = make_writer(file, columns)

        for row in rows:
            writer.writerow(row)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, datetime):
        return value.isoformat(sep=" ")

    return str(value)


def find_column(
    header: list[str],
    aliases: set[str],
) -> int | None:
    normalized_aliases = {
        normalize_header(alias)
        for alias in aliases
    }

    for index, name in enumerate(header):
        if normalize_header(name) in normalized_aliases:
            return index

    return None


def elapsed_text(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} sec"

    if seconds < 3600:
        return f"{seconds / 60:.1f} min"

    return f"{seconds / 3600:.2f} hours"


# =============================================================================
# WARNING COLLECTOR
# =============================================================================

class WarningCollector:
    """
    Keeps complete warning counts and a bounded set of examples.

    The CSV report contains examples, while audit.json and summary.md
    contain the total number of warnings.
    """

    def __init__(self, max_examples: int = MAX_WARNING_EXAMPLES):
        self.max_examples = max_examples
        self.counts: Counter = Counter()
        self.examples: list[dict[str, Any]] = []

    def add(
        self,
        warning_type: str,
        **kwargs: Any,
    ) -> None:
        self.counts[warning_type] += 1

        if len(self.examples) >= self.max_examples:
            return

        row = {
            "type": warning_type,
            "source": "",
            "path": "",
            "line": "",
            "scenario": "",
            "event_id": "",
            "details_reference": "",
            "message": "",
        }

        row.update(kwargs)
        self.examples.append(row)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


# =============================================================================
# PATH RESOLUTION
# =============================================================================

def resolve_project_root(
    explicit_root: Path | None,
) -> Path:
    if explicit_root:
        return explicit_root.resolve()

    return Path(__file__).resolve().parent.parent


def find_first_file(
    root: Path,
    filename: str,
) -> Path | None:
    matches = list(root.rglob(filename))

    if not matches:
        return None

    return sorted(
        matches,
        key=lambda path: (len(path.parts), str(path)),
    )[0]


def build_detail_index(
    answers_dir: Path,
) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)

    for path in answers_dir.rglob("*.csv"):
        index[path.name.lower()].append(path)

    return index


def resolve_detail_file(
    reference: str,
    answers_dir: Path,
    index: dict[str, list[Path]],
) -> Path | None:
    reference = reference.strip().strip('"')

    if not reference:
        return None

    normalized = reference.replace("\\", "/").strip("/")

    candidates = [
        answers_dir / normalized,
        answers_dir / Path(normalized).name,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    basename = Path(normalized).name.lower()
    matches = index.get(basename, [])

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        for match in matches:
            relative = (
                match.relative_to(answers_dir)
                .as_posix()
                .lower()
            )

            if relative.endswith(normalized.lower()):
                return match

    return None


# =============================================================================
# GROUND TRUTH
# =============================================================================

@dataclass
class Incident:
    dataset: str
    scenario: str
    details_reference: str
    user: str
    start_raw: str
    end_raw: str
    start: datetime | None
    end: datetime | None
    details_path: str = ""
    details_resolved: bool = False


def load_ground_truth(
    answers_dir: Path,
    warnings: WarningCollector,
) -> list[Incident]:

    insiders_path = find_first_file(
        answers_dir,
        "insiders.csv",
    )

    if insiders_path is None:
        raise FileNotFoundError(
            f"insiders.csv not found under {answers_dir}"
        )

    detail_index = build_detail_index(answers_dir)
    incidents: list[Incident] = []

    with insiders_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
        errors="replace",
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("insiders.csv has no header")

        header_map = {
            normalize_header(name): name
            for name in reader.fieldnames
        }

        selected: dict[str, str] = {}

        for logical_name, aliases in HEADER_ALIASES.items():
            found = None

            for alias in aliases:
                key = normalize_header(alias)

                if key in header_map:
                    found = header_map[key]
                    break

            if found is None:
                raise ValueError(
                    f"Could not identify column '{logical_name}' "
                    f"in insiders.csv. Headers: {reader.fieldnames}"
                )

            selected[logical_name] = found

        for row_number, row in enumerate(reader, start=2):
            dataset = (
                row.get(selected["dataset"]) or ""
            ).strip()

            if dataset != "4.2":
                continue

            scenario = (
                row.get(selected["scenario"]) or ""
            ).strip()

            details_reference = (
                row.get(selected["details"]) or ""
            ).strip()

            user = (
                row.get(selected["user"]) or ""
            ).strip()

            start_raw = (
                row.get(selected["start"]) or ""
            ).strip()

            end_raw = (
                row.get(selected["end"]) or ""
            ).strip()

            start = parse_datetime(start_raw)
            end = parse_datetime(end_raw)

            detail_path = resolve_detail_file(
                details_reference,
                answers_dir,
                detail_index,
            )

            incident = Incident(
                dataset=dataset,
                scenario=scenario,
                details_reference=details_reference,
                user=user,
                start_raw=start_raw,
                end_raw=end_raw,
                start=start,
                end=end,
                details_path=str(detail_path) if detail_path else "",
                details_resolved=detail_path is not None,
            )

            incidents.append(incident)

            if start is None or end is None:
                warnings.add(
                    "incident_datetime_parse_error",
                    path=str(insiders_path),
                    line=row_number,
                    scenario=scenario,
                    details_reference=details_reference,
                    message=(
                        f"Could not parse interval: "
                        f"{start_raw!r} - {end_raw!r}"
                    ),
                )

            if detail_path is None:
                warnings.add(
                    "details_file_not_found",
                    path=str(insiders_path),
                    line=row_number,
                    scenario=scenario,
                    details_reference=details_reference,
                    message="Detailed observable file not found",
                )

            if start is not None and end is not None and end < start:
                warnings.add(
                    "invalid_incident_interval",
                    path=str(insiders_path),
                    line=row_number,
                    scenario=scenario,
                    details_reference=details_reference,
                    message="Incident end precedes incident start",
                )

    return incidents


def summarize_incidents(
    incidents: list[Incident],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:

    scenario_counts: Counter = Counter()
    scenario_users: dict[str, set[str]] = defaultdict(set)
    scenario_durations: dict[str, list[float]] = defaultdict(list)

    interval_rows: list[dict[str, Any]] = []

    for incident in incidents:
        scenario_counts[incident.scenario] += 1
        scenario_users[incident.scenario].add(incident.user)

        duration = None

        if incident.start and incident.end:
            duration = (
                comparable_datetime(incident.end)
                - comparable_datetime(incident.start)
            ).total_seconds() / 3600

            scenario_durations[incident.scenario].append(duration)

        interval_rows.append({
            "dataset": incident.dataset,
            "scenario": incident.scenario,
            "user": incident.user,
            "start": incident.start_raw,
            "end": incident.end_raw,
            "duration_hours": duration,
            "details_reference": incident.details_reference,
            "details_path": incident.details_path,
            "details_resolved": incident.details_resolved,
        })

    scenario_rows: list[dict[str, Any]] = []

    for scenario in sorted(scenario_counts):
        durations = scenario_durations[scenario]

        scenario_rows.append({
            "scenario": scenario,
            "incident_count": scenario_counts[scenario],
            "unique_users": len(scenario_users[scenario]),
            "duration_min_hours": (
                min(durations) if durations else None
            ),
            "duration_median_hours": (
                statistics.median(durations) if durations else None
            ),
            "duration_max_hours": (
                max(durations) if durations else None
            ),
        })

    return interval_rows, scenario_rows


# =============================================================================
# DETAILED OBSERVABLE FILES
# =============================================================================

def parse_detail_file(
    path: Path,
    incident: Incident,
    warnings: WarningCollector,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    Counter,
]:

    """
    Parse one irregular observable file.

    A source event ID may occur more than once in the detail files.
    We preserve all such records instead of silently discarding them.

    Returns:
        events_by_source: modality -> list of detail records
        modality_counts: number of detail records per modality
    """

    events_by_source: dict[
        str, list[dict[str, Any]]
    ] = defaultdict(list)

    counts: Counter = Counter()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
        errors="replace",
    ) as file:

        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            if not row or not any(value.strip() for value in row):
                continue

            kind = row[0].strip().lower()

            if kind not in DETAIL_TYPES:
                warnings.add(
                    "unknown_detail_record_type",
                    path=str(path),
                    line=line_number,
                    scenario=incident.scenario,
                    message=f"Unknown record type: {kind!r}",
                )
                continue

            # Common prefix:
            # type, event_id, timestamp, user, pc, ...
            if len(row) < 5:
                warnings.add(
                    "short_detail_record",
                    path=str(path),
                    line=line_number,
                    scenario=incident.scenario,
                    message=f"Only {len(row)} fields",
                )
                continue

            event_id = normalize_id(row[1])

            if not event_id:
                warnings.add(
                    "empty_detail_event_id",
                    path=str(path),
                    line=line_number,
                    scenario=incident.scenario,
                    message="Empty event ID",
                )
                continue

            timestamp_raw = row[2].strip()
            timestamp = parse_datetime(timestamp_raw)

            if timestamp is None:
                warnings.add(
                    "detail_datetime_parse_error",
                    path=str(path),
                    line=line_number,
                    scenario=incident.scenario,
                    event_id=event_id,
                    message=f"Unparseable timestamp: {timestamp_raw!r}",
                )

            record = {
                "source": kind,
                "event_id": event_id,
                "scenario": incident.scenario,
                "incident_user": incident.user,
                "detail_file": str(path),
                "detail_line": line_number,
                "detail_user": row[3].strip(),
                "detail_pc": row[4].strip(),
                "detail_timestamp": timestamp_raw,
                "detail_datetime": timestamp,
            }

            events_by_source[kind].append(record)
            counts[kind] += 1

    return events_by_source, counts


def load_detail_events(
    incidents: list[Incident],
    warnings: WarningCollector,
) -> tuple[
    dict[str, dict[str, list[dict[str, Any]]]],
    Counter,
    Counter,
]:

    """
    Build per-modality indexes:

        events_by_source["http"][event_id] -> list of detail records

    Lists are intentional: an ID may be referenced in multiple detail files.
    """

    events_by_source: dict[
        str, dict[str, list[dict[str, Any]]]
    ] = {
        source: defaultdict(list)
        for source in DETAIL_TYPES
    }

    total_counts: Counter = Counter()
    unique_ids: Counter = Counter()

    processed_paths: set[str] = set()

    for incident in incidents:
        if not incident.details_resolved:
            continue

        path = Path(incident.details_path)
        path_key = str(path.resolve()).casefold()

        if path_key in processed_paths:
            warnings.add(
                "duplicate_detail_file_reference",
                path=str(path),
                scenario=incident.scenario,
                message=(
                    "The same detail file was referenced more than once"
                ),
            )
            continue

        processed_paths.add(path_key)

        file_events, file_counts = parse_detail_file(
            path,
            incident,
            warnings,
        )

        total_counts.update(file_counts)

        for source, records in file_events.items():
            for record in records:
                event_id = record["event_id"]

                if events_by_source[source][event_id]:
                    warnings.add(
                        "duplicate_id_across_detail_records",
                        source=source,
                        path=str(path),
                        scenario=incident.scenario,
                        event_id=event_id,
                        message=(
                            "The same ID occurs in multiple detail records"
                        ),
                    )

                events_by_source[source][event_id].append(record)

    for source in DETAIL_TYPES:
        unique_ids[source] = len(events_by_source[source])

    return events_by_source, total_counts, unique_ids


# =============================================================================
# SOURCE CSV PROFILING AND MATCHING
# =============================================================================

@dataclass
class SourceProfile:
    source: str
    path: str

    rows: int = 0
    malformed_rows: int = 0

    blank_id_rows: int = 0
    blank_user_rows: int = 0
    blank_date_rows: int = 0

    date_parse_errors: int = 0

    unique_users: int = 0
    unique_pcs: int = 0

    min_date: str = ""
    max_date: str = ""

    matched_observable_ids: int = 0
    missing_observable_ids: int = 0

    matched_detail_records: int = 0
    missing_detail_records: int = 0

    duplicate_matched_source_ids: int = 0
    metadata_mismatch_records: int = 0

    event_counts: dict[str, int] = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)
    schema_missing_columns: list[str] = field(default_factory=list)

    elapsed_seconds: float = 0.0


def profile_source(
    source: str,
    path: Path,
    wanted_events: dict[str, list[dict[str, Any]]],
    matching_writer: csv.DictWriter,
    warnings: WarningCollector,
) -> SourceProfile:

    """
    Read a source CSV in one streaming pass.

    - Does not load the source CSV into RAM.
    - Uses a prebuilt event-ID index.
    - Writes matched records directly to observable_matching.csv.
    - Writes unmatched detail records after scanning the source.
    """

    started = time.perf_counter()

    profile = SourceProfile(
        source=source,
        path=str(path),
    )

    header = read_header(path)
    profile.columns = header

    normalized_header = [
        normalize_header(name)
        for name in header
    ]

    column_index = {
        name: index
        for index, name in enumerate(normalized_header)
    }

    required = SOURCE_REQUIRED_FIELDS[source]

    missing_columns = sorted(
        required - set(normalized_header)
    )

    profile.schema_missing_columns = missing_columns

    if missing_columns:
        warnings.add(
            "source_schema_mismatch",
            source=source,
            path=str(path),
            message=(
                "Missing columns: " + ", ".join(missing_columns)
            ),
        )

    def index_of(name: str) -> int | None:
        return column_index.get(name)

    id_col = index_of("id")
    date_col = index_of("date")
    user_col = index_of("user")
    pc_col = index_of("pc")
    activity_col = index_of("activity")

    if None in (id_col, date_col, user_col, pc_col):
        raise ValueError(
            f"{path.name}: mandatory id/date/user/pc columns "
            f"are missing. Header: {header}"
        )

    # Preallocated structures.
    users: set[str] = set()
    pcs: set[str] = set()

    matched_ids: set[str] = set()
    seen_matched_source_ids: set[str] = set()

    event_counts: Counter = Counter()

    min_date: datetime | None = None
    max_date: datetime | None = None

    wanted = wanted_events

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
        errors="replace",
    ) as file:

        reader = csv.reader(file)
        next(reader, None)

        for _line_number, row in enumerate(reader, start=2):
            profile.rows += 1

            if len(row) != len(header):
                profile.malformed_rows += 1

            def value_at(index: int, row: list[str] = row) -> str:
                if index is None or index >= len(row):
                    return ""

                return row[index].strip()

            event_id = normalize_id(value_at(id_col))
            date_raw = value_at(date_col)
            user = value_at(user_col)
            pc = value_at(pc_col)

            if not event_id:
                profile.blank_id_rows += 1

            if user:
                users.add(user)
            else:
                profile.blank_user_rows += 1

            if pc:
                pcs.add(pc)

            if not date_raw:
                profile.blank_date_rows += 1
            else:
                parsed_date = parse_datetime(date_raw)

                if parsed_date is None:
                    profile.date_parse_errors += 1
                else:
                    normalized_date = comparable_datetime(parsed_date)

                    if min_date is None or normalized_date < min_date:
                        min_date = normalized_date

                    if max_date is None or normalized_date > max_date:
                        max_date = normalized_date

            if activity_col is not None:
                activity = value_at(activity_col)
                event_counts[activity or "<empty>"] += 1
            else:
                event_counts[source] += 1

            if not event_id:
                continue

            detail_records = wanted.get(event_id)

            if not detail_records:
                continue

            # Count repeated occurrences of a relevant ID in the raw source.
            if event_id in seen_matched_source_ids:
                profile.duplicate_matched_source_ids += 1
            else:
                seen_matched_source_ids.add(event_id)
                matched_ids.add(event_id)

            # Parse source timestamp only for matching events.
            source_datetime = parse_datetime(date_raw)

            for detail in detail_records:
                mismatches: list[str] = []

                detail_user = detail["detail_user"]
                detail_pc = detail["detail_pc"]
                detail_datetime = detail["detail_datetime"]

                if detail_user and user:
                    if detail_user.casefold() != user.casefold():
                        mismatches.append("user")

                if detail_pc and pc:
                    if detail_pc.casefold() != pc.casefold():
                        mismatches.append("pc")

                if detail_datetime and source_datetime:
                    if comparable_datetime(detail_datetime) != (
                        comparable_datetime(source_datetime)
                    ):
                        mismatches.append("timestamp")

                if mismatches:
                    profile.metadata_mismatch_records += 1

                matching_writer.writerow({
                    "source": source,
                    "event_id": event_id,
                    "matched": True,
                    "scenario": detail["scenario"],
                    "incident_user": detail["incident_user"],
                    "detail_file": detail["detail_file"],
                    "detail_line": detail["detail_line"],
                    "detail_user": detail_user,
                    "source_user": user,
                    "detail_pc": detail_pc,
                    "source_pc": pc,
                    "detail_timestamp": detail["detail_timestamp"],
                    "source_timestamp": date_raw,
                    "metadata_mismatches": ";".join(mismatches),
                })

    profile.unique_users = len(users)
    profile.unique_pcs = len(pcs)

    profile.min_date = (
        min_date.isoformat(sep=" ")
        if min_date else ""
    )

    profile.max_date = (
        max_date.isoformat(sep=" ")
        if max_date else ""
    )

    profile.matched_observable_ids = len(matched_ids)

    profile.missing_observable_ids = (
        len(wanted) - len(matched_ids)
    )

    profile.matched_detail_records = sum(
        len(records)
        for event_id, records in wanted.items()
        if event_id in matched_ids
    )

    profile.missing_detail_records = (
        sum(len(records) for records in wanted.values())
        - profile.matched_detail_records
    )

    profile.event_counts = dict(event_counts)

    # Write one unmatched row for each detail record, not just each ID.
    for event_id, detail_records in wanted.items():
        if event_id in matched_ids:
            continue

        for detail in detail_records:
            matching_writer.writerow({
                "source": source,
                "event_id": event_id,
                "matched": False,
                "scenario": detail["scenario"],
                "incident_user": detail["incident_user"],
                "detail_file": detail["detail_file"],
                "detail_line": detail["detail_line"],
                "detail_user": detail["detail_user"],
                "source_user": "",
                "detail_pc": detail["detail_pc"],
                "source_pc": "",
                "detail_timestamp": detail["detail_timestamp"],
                "source_timestamp": "",
                "metadata_mismatches": "",
            })

    profile.elapsed_seconds = time.perf_counter() - started

    return profile


# =============================================================================
# AUXILIARY FILES: LDAP AND PSYCHOMETRIC
# =============================================================================

def profile_auxiliary_file(
    path: Path,
    source_name: str,
) -> dict[str, Any]:

    header = read_header(path)

    user_col = find_column(
        header,
        {"user_id", "user", "username"},
    )

    users: set[str] = set()

    rows = 0
    malformed = 0

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
        errors="replace",
    ) as file:

        reader = csv.reader(file)
        next(reader, None)

        for row in reader:
            rows += 1

            if len(row) != len(header):
                malformed += 1

            if user_col is not None and user_col < len(row):
                user = row[user_col].strip()

                if user:
                    users.add(user)

    return {
        "source": source_name,
        "snapshot": (
            path.stem if source_name == "ldap" else ""
        ),
        "path": str(path),
        "rows": rows,
        "unique_users": len(users),
        "malformed_rows": malformed,
        "columns": header,
    }


def profile_ldap(
    extracted_dir: Path,
) -> list[dict[str, Any]]:

    ldap_dir = extracted_dir / "LDAP"

    if not ldap_dir.is_dir():
        return []

    results = []

    for path in sorted(ldap_dir.glob("*.csv")):
        results.append(
            profile_auxiliary_file(path, "ldap")
        )

    return results


# =============================================================================
# REPORT GENERATION
# =============================================================================

def create_summary(
    project_root: Path,
    cert_root: Path,
    output_dir: Path,
    incidents: list[Incident],
    scenario_rows: list[dict[str, Any]],
    detail_counts: Counter,
    detail_unique_ids: Counter,
    source_profiles: list[SourceProfile],
    auxiliary_profiles: list[dict[str, Any]],
    warnings: WarningCollector,
    total_elapsed: float,
) -> str:

    lines: list[str] = []

    lines.extend([
        "# CERT r4.2 audit report",
        "",
        f"- Project root: `{project_root}`",
        f"- CERT root: `{cert_root}`",
        f"- Output directory: `{output_dir}`",
        f"- Total runtime: **{elapsed_text(total_elapsed)}**",
        "",
        "## Ground truth",
        "",
        f"- Incidents in release 4.2: **{len(incidents)}**",
        "- Resolved detail files: **"
        f"{sum(item.details_resolved for item in incidents)}**",
        "- Unresolved detail files: **"
        f"{sum(not item.details_resolved for item in incidents)}**",
        "",
        "| Scenario | Incidents | Unique users | Median duration, hours |",
        "|---|---:|---:|---:|",
    ])

    for row in scenario_rows:
        median = row["duration_median_hours"]

        median_text = (
            f"{median:.2f}"
            if median is not None
            else "n/a"
        )

        lines.append(
            f"| {row['scenario']} | {row['incident_count']} "
            f"| {row['unique_users']} | {median_text} |"
        )

    lines.extend([
        "",
        "## Detailed observable events",
        "",
        "| Modality | Detail records | Unique IDs |",
        "|---|---:|---:|",
    ])

    for source in sorted(DETAIL_TYPES):
        lines.append(
            f"| {source} | {detail_counts.get(source, 0):,} "
            f"| {detail_unique_ids.get(source, 0):,} |"
        )

    lines.extend([
        "",
        "## Source CSV profiles",
        "",
        "| Source | Rows | Users | PCs | Malformed | "
        "Date errors | Matched IDs | Missing IDs | "
        "Matched records | Missing records | Runtime |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for profile in source_profiles:
        lines.append(
            f"| {profile.source} | {profile.rows:,} "
            f"| {profile.unique_users:,} "
            f"| {profile.unique_pcs:,} "
            f"| {profile.malformed_rows:,} "
            f"| {profile.date_parse_errors:,} "
            f"| {profile.matched_observable_ids:,} "
            f"| {profile.missing_observable_ids:,} "
            f"| {profile.matched_detail_records:,} "
            f"| {profile.missing_detail_records:,} "
            f"| {elapsed_text(profile.elapsed_seconds)} |"
        )

    lines.extend([
        "",
        "## Auxiliary files",
        "",
        "| Source | Snapshot | Rows | Users | Malformed |",
        "|---|---|---:|---:|---:|",
    ])

    for item in auxiliary_profiles:
        lines.append(
            f"| {item['source']} | {item['snapshot']} "
            f"| {item['rows']:,} "
            f"| {item['unique_users']:,} "
            f"| {item['malformed_rows']:,} |"
        )

    lines.extend([
        "",
        "## Warnings",
        "",
        f"- Total warnings: **{warnings.total}**",
        f"- Warning examples saved: **{len(warnings.examples)}**",
        f"- Maximum saved examples: **{warnings.max_examples}**",
    ])

    if warnings.counts:
        lines.extend([
            "",
            "| Warning type | Count |",
            "|---|---:|",
        ])

        for warning_type, count in sorted(warnings.counts.items()):
            lines.append(f"| {warning_type} | {count} |")

    lines.extend([
        "",
        "## Interpretation notes",
        "",
        "- Incident intervals are not automatically event-level labels.",
        "- An ID match establishes correspondence with a detailed "
        "observable record, not necessarily maliciousness.",
        "- A metadata mismatch means that user, PC or timestamp differs "
        "between the two representations.",
        "- Multiple detail records may refer to the same event ID. "
        "The report therefore distinguishes records from unique IDs.",
        "- Multiple occurrences of a matched ID in the raw source are "
        "counted separately.",
        "- Psychometric attributes should be treated separately from "
        "operationally available telemetry.",
        "- LDAP snapshots should be joined using only information "
        "available at or before the event time.",
        "- Raw source data is not modified by this script.",
        "",
    ])

    return "\n".join(lines)


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    configure_csv()

    parser = argparse.ArgumentParser(
        description="Streaming audit of CERT r4.2."
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--cert-root",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    total_started = time.perf_counter()

    warnings = WarningCollector()

    project_root = resolve_project_root(args.project_root)

    cert_root = (
        args.cert_root.resolve()
        if args.cert_root
        else project_root / "data" / "raw" / "cert" / "r4.2"
    )

    extracted_dir = cert_root / "extracted" / "r4.2"
    answers_dir = cert_root / "ground_truth" / "answers"

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else project_root / "reports" / "cert_audit"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CERT r4.2 — STREAMING DATA AUDIT")
    print("=" * 72)
    print(f"Project:   {project_root}")
    print(f"CERT:      {cert_root}")
    print(f"Extracted: {extracted_dir}")
    print(f"Answers:   {answers_dir}")
    print(f"Output:    {output_dir}")
    print()

    if not extracted_dir.is_dir():
        raise FileNotFoundError(
            f"Extracted data directory not found: {extracted_dir}"
        )

    if not answers_dir.is_dir():
        raise FileNotFoundError(
            f"Ground-truth directory not found: {answers_dir}"
        )

    # ---------------------------------------------------------------------
    # 1. Ground truth
    # ---------------------------------------------------------------------

    print("[1/6] Reading ground truth...")

    step_started = time.perf_counter()

    incidents = load_ground_truth(
        answers_dir,
        warnings,
    )

    interval_rows, scenario_rows = summarize_incidents(
        incidents
    )

    print(f"      Incidents: {len(incidents)}")

    print(
        "      Detail files resolved: "
        f"{sum(item.details_resolved for item in incidents)}"
    )

    print(
        "      Completed in "
        f"{elapsed_text(time.perf_counter() - step_started)}"
    )
    print()

    # ---------------------------------------------------------------------
    # 2. Detailed observable files
    # ---------------------------------------------------------------------

    print("[2/6] Parsing detailed observable files...")

    step_started = time.perf_counter()

    (
        events_by_source,
        detail_counts,
        detail_unique_ids,
    ) = load_detail_events(
        incidents,
        warnings,
    )

    print(
        "      Observable records: "
        f"{sum(detail_counts.values()):,}"
    )

    for source in sorted(DETAIL_TYPES):
        print(
            f"      {source:>8}: "
            f"{detail_counts.get(source, 0):,} records, "
            f"{detail_unique_ids.get(source, 0):,} unique IDs"
        )

    print(
        "      Completed in "
        f"{elapsed_text(time.perf_counter() - step_started)}"
    )
    print()

    # ---------------------------------------------------------------------
    # 3. Source CSVs and exact ID matching
    # ---------------------------------------------------------------------

    print("[3/6] Profiling source CSVs and matching IDs...")

    source_profiles: list[SourceProfile] = []

    matching_path = output_dir / "observable_matching.csv"

    with matching_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as matching_file:

        matching_writer = make_writer(
            matching_file,
            MATCH_COLUMNS,
        )

        for source, filename in SOURCE_FILES.items():
            path = extracted_dir / filename

            if not path.is_file():
                warnings.add(
                    "source_file_not_found",
                    source=source,
                    path=str(path),
                    message="Source CSV not found",
                )

                print(f"      WARNING: {filename} not found")
                continue

            print(
                f"      Processing {filename}...",
                flush=True,
            )

            profile = profile_source(
                source=source,
                path=path,
                wanted_events=events_by_source[source],
                matching_writer=matching_writer,
                warnings=warnings,
            )

            source_profiles.append(profile)

            print(
                f"      {profile.rows:,} rows | "
                f"{profile.unique_users:,} users | "
                f"{profile.matched_observable_ids:,} matched IDs | "
                f"{profile.missing_observable_ids:,} missing IDs | "
                f"{profile.matched_detail_records:,} matched records | "
                f"{profile.missing_detail_records:,} missing records | "
                f"{elapsed_text(profile.elapsed_seconds)}",
                flush=True,
            )

    print()

    # ---------------------------------------------------------------------
    # 4. LDAP
    # ---------------------------------------------------------------------

    print("[4/6] Profiling LDAP snapshots...")

    step_started = time.perf_counter()

    auxiliary_profiles = profile_ldap(extracted_dir)

    print(f"      LDAP snapshots: {len(auxiliary_profiles)}")

    print(
        "      Completed in "
        f"{elapsed_text(time.perf_counter() - step_started)}"
    )
    print()

    # ---------------------------------------------------------------------
    # 5. Psychometric
    # ---------------------------------------------------------------------

    print("[5/6] Profiling psychometric data...")

    step_started = time.perf_counter()

    psychometric_path = extracted_dir / "psychometric.csv"

    if psychometric_path.is_file():
        auxiliary_profiles.append(
            profile_auxiliary_file(
                psychometric_path,
                "psychometric",
            )
        )

        print("      psychometric.csv found")
    else:
        print("      psychometric.csv not found")

    print(
        "      Completed in "
        f"{elapsed_text(time.perf_counter() - step_started)}"
    )
    print()

    # ---------------------------------------------------------------------
    # 6. Reports
    # ---------------------------------------------------------------------

    print("[6/6] Writing reports...")

    write_rows(
        output_dir / "ground_truth_intervals.csv",
        [
            "dataset",
            "scenario",
            "user",
            "start",
            "end",
            "duration_hours",
            "details_reference",
            "details_path",
            "details_resolved",
        ],
        interval_rows,
    )

    write_rows(
        output_dir / "ground_truth_scenarios.csv",
        [
            "scenario",
            "incident_count",
            "unique_users",
            "duration_min_hours",
            "duration_median_hours",
            "duration_max_hours",
        ],
        scenario_rows,
    )

    source_rows = []

    for profile in source_profiles:
        row = asdict(profile)

        row["columns"] = json.dumps(
            profile.columns,
            ensure_ascii=False,
        )

        row["schema_missing_columns"] = json.dumps(
            profile.schema_missing_columns,
            ensure_ascii=False,
        )

        row["event_counts"] = json.dumps(
            profile.event_counts,
            ensure_ascii=False,
        )

        source_rows.append(row)

    write_rows(
        output_dir / "source_profiles.csv",
        [
            "source",
            "path",
            "rows",
            "malformed_rows",
            "blank_id_rows",
            "blank_user_rows",
            "blank_date_rows",
            "date_parse_errors",
            "unique_users",
            "unique_pcs",
            "min_date",
            "max_date",
            "matched_observable_ids",
            "missing_observable_ids",
            "matched_detail_records",
            "missing_detail_records",
            "duplicate_matched_source_ids",
            "metadata_mismatch_records",
            "event_counts",
            "columns",
            "schema_missing_columns",
            "elapsed_seconds",
        ],
        source_rows,
    )

    detail_profile_rows = []

    for source in sorted(DETAIL_TYPES):
        detail_profile_rows.append({
            "modality": source,
            "detail_event_count": detail_counts.get(source, 0),
            "unique_detail_ids": detail_unique_ids.get(source, 0),
            "duplicate_detail_records": (
                detail_counts.get(source, 0)
                - detail_unique_ids.get(source, 0)
            ),
        })

    write_rows(
        output_dir / "detail_profiles.csv",
        [
            "modality",
            "detail_event_count",
            "unique_detail_ids",
            "duplicate_detail_records",
        ],
        detail_profile_rows,
    )

    auxiliary_rows = []

    for item in auxiliary_profiles:
        auxiliary_rows.append({
            "source": item["source"],
            "snapshot": item["snapshot"],
            "path": item["path"],
            "rows": item["rows"],
            "unique_users": item["unique_users"],
            "malformed_rows": item["malformed_rows"],
            "columns": json.dumps(
                item["columns"],
                ensure_ascii=False,
            ),
        })

    write_rows(
        output_dir / "auxiliary_profiles.csv",
        [
            "source",
            "snapshot",
            "path",
            "rows",
            "unique_users",
            "malformed_rows",
            "columns",
        ],
        auxiliary_rows,
    )

    write_rows(
        output_dir / "audit_warnings.csv",
        WARNING_COLUMNS,
        warnings.examples,
    )

    total_elapsed = time.perf_counter() - total_started

    summary = create_summary(
        project_root=project_root,
        cert_root=cert_root,
        output_dir=output_dir,
        incidents=incidents,
        scenario_rows=scenario_rows,
        detail_counts=detail_counts,
        detail_unique_ids=detail_unique_ids,
        source_profiles=source_profiles,
        auxiliary_profiles=auxiliary_profiles,
        warnings=warnings,
        total_elapsed=total_elapsed,
    )

    (output_dir / "summary.md").write_text(
        summary,
        encoding="utf-8",
    )

    audit_json = {
        "project_root": str(project_root),
        "cert_root": str(cert_root),
        "extracted_dir": str(extracted_dir),
        "answers_dir": str(answers_dir),
        "output_dir": str(output_dir),
        "total_elapsed_seconds": total_elapsed,
        "incident_count": len(incidents),
        "scenario_counts": dict(
            Counter(
                item.scenario
                for item in incidents
            )
        ),
        "detail_event_counts": dict(detail_counts),
        "detail_unique_id_counts": dict(detail_unique_ids),
        "source_profiles": [
            asdict(profile)
            for profile in source_profiles
        ],
        "auxiliary_profiles": auxiliary_profiles,
        "warning_total": warnings.total,
        "warning_examples_saved": len(warnings.examples),
        "warning_counts": dict(warnings.counts),
    }

    (output_dir / "audit.json").write_text(
        json.dumps(
            audit_json,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 72)
    print("AUDIT COMPLETED")
    print("=" * 72)

    print(f"Total time: {elapsed_text(total_elapsed)}")
    print(f"Warnings:   {warnings.total}")
    print(
        f"Saved warning examples: "
        f"{len(warnings.examples)}"
    )

    print(f"Reports:    {output_dir}")
    print()
    print("Main report:       summary.md")
    print("Source profiles:   source_profiles.csv")
    print("Ground truth:      ground_truth_intervals.csv")
    print("Scenario summary:  ground_truth_scenarios.csv")
    print("Detail profiles:   detail_profiles.csv")
    print("Observable match:  observable_matching.csv")
    print("Auxiliary data:    auxiliary_profiles.csv")
    print("Warnings:          audit_warnings.csv")
    print()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except KeyboardInterrupt:
        print(
            "\nAudit interrupted by user.",
            file=sys.stderr,
        )
        raise SystemExit(130) from None

    except Exception as error:
        print(
            f"\nAUDIT FAILED: {error}",
            file=sys.stderr,
        )
        raise
