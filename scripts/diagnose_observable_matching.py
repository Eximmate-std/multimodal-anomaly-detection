from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds


ROOT = Path(__file__).resolve().parents[1]

OBSERVABLE_PATH = (
    ROOT / "reports" / "cert_audit" / "observable_matching.csv"
)

PARQUET_PATH = (
    ROOT / "data" / "processed" / "cert_r4.2" / "events"
)


def main():
    print("=" * 72)
    print("CERT r4.2 — OBSERVABLE MATCHING DIAGNOSTIC")
    print("=" * 72)

    # ---------------------------------------------------------
    # 1. Load observable ground truth
    # ---------------------------------------------------------
    print("\n[1] Loading observable ground truth...")

    if not OBSERVABLE_PATH.exists():
        raise FileNotFoundError(
            f"Observable file not found: {OBSERVABLE_PATH}"
        )

    observable = pd.read_csv(
        OBSERVABLE_PATH,
        dtype=str,
        keep_default_na=False,
    )

    required = {"source", "event_id", "matched"}

    missing = required - set(observable.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    observable["source"] = observable["source"].str.strip()
    observable["event_id"] = observable["event_id"].str.strip()

    observable = observable[
        observable["matched"].str.strip().str.lower().isin(
            {"true", "1", "yes"}
        )
    ].copy()

    observable_keys = set(
        zip(observable["source"], observable["event_id"], strict=False)
    )

    print(f"Observable rows: {len(observable):,}")
    print(f"Unique keys:     {len(observable_keys):,}")

    print("\nObservable records by source:")
    for source, count in observable["source"].value_counts().items():
        print(f"  {source:10s} {count:>8,}")

    # ---------------------------------------------------------
    # 2. Open Parquet dataset
    # ---------------------------------------------------------
    print("\n[2] Opening Parquet dataset...")

    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Parquet directory not found: {PARQUET_PATH}"
        )

    dataset = ds.dataset(
        str(PARQUET_PATH),
        format="parquet",
        partitioning="hive",
    )

    print("Parquet schema:")
    print(dataset.schema)

    required_parquet = {"source", "event_id", "observable_label"}
    missing = required_parquet - set(dataset.schema.names)

    if missing:
        raise ValueError(
            f"Missing columns in Parquet: {sorted(missing)}"
        )

    # ---------------------------------------------------------
    # 3. Independently match source + event_id
    # ---------------------------------------------------------
    print("\n[3] Scanning Parquet files...")

    scanner = dataset.scanner(
        columns=["source", "event_id", "observable_label"],
        batch_size=500_000,
    )

    matched_keys = set()
    matched_rows = 0
    observable_true_rows = 0
    parquet_rows = 0

    source_matches = Counter()
    source_true_labels = Counter()

    sample_rows = []

    for batch in scanner.to_batches():
        data = batch.to_pydict()

        sources = data["source"]
        event_ids = data["event_id"]
        labels = data["observable_label"]

        for source, event_id, label in zip(
            sources, event_ids, labels, strict=False
        ):
            parquet_rows += 1

            if source is None or event_id is None:
                continue

            key = (str(source).strip(), str(event_id).strip())

            if key in observable_keys:
                matched_rows += 1
                matched_keys.add(key)
                source_matches[key[0]] += 1

                if len(sample_rows) < 10:
                    sample_rows.append(key)

            if label is True or label == 1:
                observable_true_rows += 1
                source_true_labels[str(source)] += 1

    # ---------------------------------------------------------
    # 4. Results
    # ---------------------------------------------------------
    print("\n" + "=" * 72)
    print("DIAGNOSTIC RESULTS")
    print("=" * 72)

    print(f"Parquet rows scanned:       {parquet_rows:,}")
    print(f"Observable keys expected:   {len(observable_keys):,}")
    print(f"Observable keys found:      {len(matched_keys):,}")
    print(f"Matching Parquet rows:      {matched_rows:,}")
    print(f"True observable labels:     {observable_true_rows:,}")

    print("\nIndependent matches by source:")
    for source in sorted(observable["source"].unique()):
        expected = int(
            (observable["source"] == source).sum()
        )
        found = source_matches[source]

        print(
            f"  {source:10s} "
            f"expected={expected:5,} "
            f"found={found:5,}"
        )

    print("\nExisting True labels by source:")
    for source in sorted(observable["source"].unique()):
        print(
            f"  {source:10s} "
            f"{source_true_labels[source]:,}"
        )

    print("\nSample independently matched keys:")
    for source, event_id in sample_rows:
        print(f"  ({source}, {event_id})")

    missing_keys = observable_keys - matched_keys

    print(f"\nKeys not found in Parquet: {len(missing_keys):,}")

    if missing_keys:
        print("First missing keys:")
        for key in list(sorted(missing_keys))[:10]:
            print(f"  {key}")

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
