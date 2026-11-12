from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.prepare_cert_for_models import prepare_dataset


def test_prepare_cert_creates_separate_labels_and_user_day_features(
    tmp_path: Path,
) -> None:
    events_dir = tmp_path / "events"
    events_dir.mkdir()

    start = datetime(2010, 1, 1, 9, 0, 0)
    rows = []
    for day in range(20):
        timestamp = start + timedelta(days=day)
        rows.append(
            {
                "timestamp": timestamp,
                "source": "logon",
                "event_id": f"{{U1-{day:02d}}}",
                "event_user": "U1",
                "pc": "PC1",
                "activity": "Logon",
                "ldap_role": "analyst",
                "ldap_snapshot_date": datetime(2010, 1, 1),
                "url": None,
                "filename": None,
                "size": None,
                "attachments": None,
            }
        )

    # This observable event is executed under a different account.
    alternate_timestamp = start + timedelta(days=6, hours=1)
    rows.append(
        {
            "timestamp": alternate_timestamp,
            "source": "device",
            "event_id": "{ALT0001}",
            "event_user": "U2",
            "pc": "PC2",
            "activity": "Connect",
            "ldap_role": "engineer",
            "ldap_snapshot_date": datetime(2010, 1, 1),
            "url": None,
            "filename": None,
            "size": None,
            "attachments": None,
        }
    )

    # This observable event is executed by the incident user.
    incident_timestamp = start + timedelta(days=6, hours=2)
    rows.append(
        {
            "timestamp": incident_timestamp,
            "source": "logon",
            "event_id": "{POS0002}",
            "event_user": "U1",
            "pc": "PC1",
            "activity": "Logon",
            "ldap_role": "analyst",
            "ldap_snapshot_date": datetime(2010, 1, 1),
        }
    )

    # Exercise URL host parsing, file extensions, and email numeric fields.
    rows.extend(
        [
            {
                "timestamp": start + timedelta(days=10),
                "source": "http",
                "event_id": "{HTTP0001}",
                "event_user": "U1",
                "pc": "PC1",
                "activity": None,
                "ldap_role": "analyst",
                "ldap_snapshot_date": datetime(2010, 1, 1),
                "url": "https://example.com/path?q=1",
                "filename": None,
                "size": None,
                "attachments": None,
            },
            {
                "timestamp": start + timedelta(days=11),
                "source": "file",
                "event_id": "{FILE0001}",
                "event_user": "U1",
                "pc": "PC1",
                "activity": None,
                "ldap_role": "analyst",
                "ldap_snapshot_date": datetime(2010, 1, 1),
                "url": None,
                "filename": "report.PDF",
                "size": None,
                "attachments": None,
            },
            {
                "timestamp": start + timedelta(days=12),
                "source": "email",
                "event_id": "{EMAIL001}",
                "event_user": "U1",
                "pc": "PC1",
                "activity": None,
                "ldap_role": "analyst",
                "ldap_snapshot_date": datetime(2010, 1, 1),
                "url": None,
                "filename": None,
                "size": "1200",
                "attachments": "2",
            },
        ]
    )

    pq.write_table(pa.Table.from_pylist(rows), events_dir / "events.parquet")

    observable_file = tmp_path / "observable_matching.csv"
    observable_file.write_text(
        "source,event_id,matched,scenario,incident_user,detail_file,"
        "detail_line,detail_user,source_user,source_pc,source_timestamp\n"
        "device,alt0001,True,3,U1,incident-1.csv,10,U2,U2,PC2,"
        "01/07/2010 10:00:00\n"
        "logon,pos0002,True,3,U1,incident-1.csv,11,U1,U1,PC1,"
        "01/07/2010 11:00:00\n",
        encoding="utf-8",
    )

    intervals_file = tmp_path / "ground_truth_intervals.csv"
    intervals_file.write_text(
        "dataset,scenario,user,start,end\n"
        "4.2,3,U1,01/07/2010 00:00:00,01/08/2010 23:59:59\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "model_ready"
    report = prepare_dataset(
        events_dir=events_dir,
        observable_file=observable_file,
        intervals_file=intervals_file,
        output_dir=output_dir,
        expected_observables=2,
        expected_incidents=1,
        threads=1,
        memory_limit="1GB",
    )

    assert report["counts"]["source_events"] == 25
    assert report["counts"]["observable_events"] == 2
    assert report["counts"]["observable_events_under_other_accounts"] == 1
    assert (output_dir / "features" / "user_day.parquet").is_file()
    assert (output_dir / "splits" / "train.parquet").is_file()
    assert (output_dir / "splits" / "validation.parquet").is_file()
    assert (output_dir / "splits" / "test.parquet").is_file()

    table = pq.read_table(output_dir / "features" / "user_day.parquet")
    user_days = table.to_pylist()

    alternate_day = next(row for row in user_days if row["user_id"] == "U2")
    assert alternate_day["observable_label"] == 1
    assert alternate_day["incident_label"] == 0
    assert alternate_day["device_connect_count"] == 1
    assert alternate_day["device_disconnect_count"] == 0

    incident_day = next(
        row
        for row in user_days
        if row["user_id"] == "U1" and row["event_date"] == datetime(2010, 1, 7).date()
    )
    assert incident_day["incident_label"] == 1
    assert incident_day["observable_label"] == 1
    assert incident_day["logon_login_count"] == 2

    http_day = next(
        row
        for row in user_days
        if row["event_date"] == datetime(2010, 1, 11).date()
    )
    assert http_day["http_unique_hosts"] == 1
    assert http_day["http_unique_urls"] == 1

    file_day = next(
        row
        for row in user_days
        if row["event_date"] == datetime(2010, 1, 12).date()
    )
    assert file_day["file_unique_extensions"] == 1

    email_day = next(
        row
        for row in user_days
        if row["event_date"] == datetime(2010, 1, 13).date()
    )
    assert email_day["email_mean_size"] == 1200
    assert email_day["email_attachments_sum"] == 2

    metadata = json.loads(
        (output_dir / "features" / "feature_columns.json").read_text(encoding="utf-8")
    )
    assert "user_id" not in metadata["numeric_features"]
    assert "incident_label" not in metadata["numeric_features"]
    assert "ldap_role" in metadata["categorical_features"]

    matching = json.loads(
        (output_dir / "reports" / "matching_validation.json").read_text(
            encoding="utf-8"
        )
    )
    assert matching["matched_composite_keys"] == 2
    assert matching["missing_composite_keys"] == 0
    assert matching["source_user_mismatches"] == 0
