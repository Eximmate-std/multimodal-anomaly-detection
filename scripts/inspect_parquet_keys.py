
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

OBSERVABLE_PATH = (
    ROOT / "reports" / "cert_audit" / "observable_matching.csv"
)

PARQUET_PATH = (
    ROOT / "data" / "processed" / "cert_r4.2" / "events"
)


def main():
    print("=" * 72)
    print("CERT r4.2 — PARQUET KEY INSPECTION")
    print("=" * 72)

    import pandas as pd

    observable = pd.read_csv(
        OBSERVABLE_PATH,
        dtype=str,
        keep_default_na=False,
    )

    observable["source"] = observable["source"].str.strip()
    observable["event_id"] = observable["event_id"].str.strip()

    expected_ids = set(observable["event_id"])
    expected_keys = set(zip(observable["source"], observable["event_id"]))

    dataset = ds.dataset(str(PARQUET_PATH), format="parquet")

    # ---------------------------------------------------------
    # 1. Inspect the first physical Parquet fragment
    # ---------------------------------------------------------
    print("\n[1] First Parquet fragment")

    fragments = list(dataset.get_fragments())

    print(f"Fragments found: {len(fragments)}")

    if not fragments:
        raise RuntimeError("No Parquet fragments found")

    fragment = fragments[0]
    print(f"First fragment: {fragment.path}")

    table = fragment.to_table(
        columns=["source", "event_id", "event_user"],
    ).slice(0, 20)

    print("\nFirst 20 rows:")
    for row in table.to_pylist():
        print(
            "source =", repr(row["source"]),
            "| event_id =", repr(row["event_id"]),
            "| user =", repr(row["event_user"]),
        )

    # ---------------------------------------------------------
    # 2. Search by event_id only, ignoring source
    # ---------------------------------------------------------
    print("\n[2] Search by event_id only")

    filtered = dataset.to_table(
        columns=["source", "event_id", "observable_label"],
        filter=ds.field("event_id").isin(list(expected_ids)),
    )

    print(f"Rows found by event_id only: {filtered.num_rows:,}")

    if filtered.num_rows:
        print("\nFirst candidate rows:")
        for row in filtered.slice(0, 30).to_pylist():
            print(
                "source =", repr(row["source"]),
                "| event_id =", repr(row["event_id"]),
                "| observable_label =", repr(row["observable_label"]),
            )

    # ---------------------------------------------------------
    # 3. Compare actual source names and keys
    # ---------------------------------------------------------
    print("\n[3] Exact key comparison")

    actual_keys = set()
    actual_sources = set()
    actual_ids = set()

    scanner = dataset.scanner(
        columns=["source", "event_id"],
        batch_size=500_000,
    )

    for batch in scanner.to_batches():
        data = batch.to_pydict()

        for source, event_id in zip(data["source"], data["event_id"]):
            if source is None or event_id is None:
                continue

            source = str(source)
            event_id = str(event_id)

            actual_sources.add(source)
            actual_ids.add(event_id)
            actual_keys.add((source, event_id))

    print("Actual source values:")
    for source in sorted(actual_sources):
        print(" ", repr(source))

    print(f"\nUnique Parquet event IDs: {len(actual_ids):,}")
    print(f"Unique Parquet source/event keys: {len(actual_keys):,}")

    id_matches = expected_ids & actual_ids
    key_matches = expected_keys & actual_keys

    print(f"\nMatching event IDs (source ignored): {len(id_matches):,}")
    print(f"Matching source/event keys:           {len(key_matches):,}")

    if id_matches:
        print("\nExamples of matching event IDs:")
        for event_id in list(sorted(id_matches))[:10]:
            print(" ", repr(event_id))

    if not key_matches and id_matches:
        print("\nExamples of source values for matching IDs:")
        for event_id in list(sorted(id_matches))[:10]:
            for source, candidate_id in actual_keys:
                if candidate_id == event_id:
                    print(
                        "expected source =",
                        repr(observable.loc[
                            observable["event_id"] == event_id, "source"
                        ].iloc[0]),
                        "| actual source =",
                        repr(source),
                        "| event_id =",
                        repr(event_id),
                    )
                    break

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
