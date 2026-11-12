# CERT r4.2: model-ready v2, stage 1

## Purpose

Stage 1 replaces the single user-day representation with an event-preserving
foundation for later multimodal experiments. It does **not** tune detectors or
attempt to improve metrics by changing class prevalence.

The original `model_ready` directory and all v1 experiments remain unchanged.
The new pipeline writes to:

`data/processed/cert_r4.2/model_ready_v2/`

## What is produced

Run:

```powershell
uv run python scripts/prepare_cert_v2_stage1.py
```

The script reads the already prepared event Parquet fragments and the two
validated audit files. It does not re-read or re-parse the 14 GB raw HTTP CSV.

- `features/user_1h.parquet`: active user × fixed one-hour windows.
- `features/user_4h.parquet`: active user × fixed four-hour windows.
- `features/user_1d.parquet`: active user × fixed calendar-day windows.
- `labels/observable_event_map.parquet`: exact observable-event provenance.
- `labels/observable_window_event_map_*.parquet`: event-to-window-to-incident
  mapping for each window width.
- `labels/window_labels_*.parquet`: labels and label provenance kept separate
  from model features, including an explicit `label_status` field.
- `splits/{1h,4h,1d}_{train,validation,test}.parquet`: chronological partitions.
- `features/feature_columns.json`: explicit feature and metadata whitelist.
- `reports/stage1_report.json`: matching, window counts, split prevalence and
  methodological decisions.
- `manifest.json`: input paths, output inventory and row counts.

The event-level source Parquet remains the authoritative source. This pipeline
does not duplicate all 32.8 million source events into another full-size export;
it retains a compact exact mapping for the 7,323 annotated observable events.

## Analysis units and window semantics

Windows are fixed wall-clock buckets aligned to the dataset timestamp axis:
1 hour, 4 hours, and 1 day. Each event belongs to exactly one window at each
resolution. The window end is exclusive.

Only **active** user-windows are emitted, i.e. a user-window must contain at
least one recorded event. The pipeline deliberately does not create synthetic
zero-activity windows: the currently established data do not fully specify
employment eligibility, account-active periods, or source-coverage intervals.
Creating a dense user-time panel now would turn unknown coverage into apparent
normality.

The first feature set is intentionally conservative:

- total event count and number of active modalities;
- distinct PCs and distinct event timestamps;
- activity span inside the window;
- after-hours and weekend event counts;
- per-modality event counts and after-hours counts.

Novelty, personal-history baselines, burst/sequence features and cross-modal
event transitions are reserved for stage 2, where their past-only construction
can be audited separately.

## Label semantics

Two different labels are retained and never merged:

- `observable_label = 1`: at least one event in this window exactly matches
  the detailed CERT observable mapping by normalized `(source, event_id)`.
- `incident_overlap = 1`: at least one event in the window belongs to the
  corresponding event user's known incident interval. This is coarse incident
  context, not proof that every event is malicious.

A zero in `observable_label` means **unlabelled / no detailed observable
confirmed**, not verified benign. The metadata table therefore also exposes
`label_status` as `observable_positive` or `unlabeled`.

Observable events performed under another account remain attached to the actual
`event_user` window. The incident account is retained as provenance and is not
substituted for the actor account. This preserves the 50 known alternate-account
observable events.

The pipeline revalidates the exact observable-key match, uniqueness, and source
metadata (user, PC and timestamp) before producing outputs.

## Temporal partitions

For each window resolution, the pipeline:

1. obtains the ordered set of calendar dates on which at least one active
   window exists;
2. places the first 70% of those dates in train, the next 15% in validation,
   and the final 15% in test;
3. assigns every fixed window wholly by its start date.

There is no random stratification, oversampling, SMOTE, or resampling of
validation/test. Natural prevalence is reported separately for both labels and
each partition. Unequal prevalence is a property of the temporal dataset, not
something to conceal by shuffling dates.

This is a chronological deployment-style split, **not** an
incident-independent split. The same long-running incident can contribute
windows to more than one partition; the report states this limitation. An
incident-disjoint sensitivity experiment should be reported separately rather
than replacing the chronological estimate.

## Leakage rules

Only columns listed under `feature_columns_by_window` are candidate model
inputs. IDs, timestamps, split names, label columns, label counts, scenario
metadata and incident identifiers are explicitly metadata and must not enter
`X`.

All imputers, scalers, encoders, personal baselines, feature selection and
threshold selection in later stages must be fitted using training data only.
The test partition is for the final locked evaluation.

## Run options

```powershell
uv run python scripts/prepare_cert_v2_stage1.py --help
```

Use `--skip-release-count-check` only for a deliberately different CERT export.
Use `--overwrite` only when intentionally rebuilding the v2 output directory.
Memory and DuckDB parallelism can be adjusted with `--memory-limit` and
`--threads`.

## Interpretation

This stage is a data-foundation change, not evidence that 1-hour or 4-hour
windows will improve detection. It creates comparable representations so that
the later experiments can test that hypothesis without changing labels or
evaluation rules. The 1h, 4h and 1d datasets should be compared on their own
natural chronological partitions, and model choice must not be based on test
metrics.
