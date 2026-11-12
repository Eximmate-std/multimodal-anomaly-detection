# CERT r4.2: model-ready v2, stage 2

## Purpose

Stage 2 adds behavioral, temporal, novelty and cross-modal features to the
event-preserving Stage 1 foundation. It does not change the Stage 1 labels or
chronological partition membership.

The script reads the unified event Parquet (including source-specific payload
columns) and the Stage 1 output. It does not reread the 14 GB raw HTTP CSV.

## Run

```powershell
uv run python scripts/prepare_cert_v2_stage2.py `
    --memory-limit 8GB `
    --threads 4
```

Output:

`data/processed/cert_r4.2/model_ready_v2_stage2/`

Use `--overwrite` only when intentionally rebuilding this directory. Stage 1
remains untouched.

## Feature families

For each of the 1-hour, 4-hour and 1-day user windows, Stage 2 produces:

1. **Activity foundations:** event counts by modality, active modalities,
   distinct PCs/timestamps, activity span, after-hours/weekend activity.
2. **Intensity:** events per window hour (normalized by the fixed 1h/4h/24h duration),
   inter-event gap statistics, maximum
   rolling event counts over 5, 15 and 60 minutes, and the number of events
   occurring in a dense 15-minute neighborhood (at least five events).
3. **Novelty:** first observed PC and activity type for a user; first observed
   HTTP host, file extension and combined email recipient string.
4. **Cross-modal transitions:** adjacent event transitions, including
   device-to-file, file-to-HTTP and device-to-HTTP transitions within 60
   minutes, plus an ordered device → file → HTTP three-event pattern.
5. **Source-specific behavior:** logon/logoff and device connect/disconnect
   counts; distinct HTTP URLs; email size and attachment summaries; distinct
   file names and extensions.
6. **Personal history:** mean and standard deviation of the previous 30 active
   windows for total and per-modality event counts, standardized deviation and
   ratio to the historical mean.

No raw PC names, URLs, filenames, email addresses, user identifiers, LDAP
attributes, psychometric attributes, scenario identifiers or labels are model
features. Categorical values are used internally to derive counts and novelty
flags only.

## Temporal and leakage policy

- Novelty is calculated chronologically: an event is marked new only at its
  first observed appearance for that user. Later events cannot change earlier
  flags.
- Personal history uses a trailing frame of at most 30 **preceding active
  windows**. The current window is excluded. Early windows have null baselines
  until history exists.
- Event burst counts use rolling timestamp ranges ending at the current event.
- Cross-modal transitions use adjacent events ordered by timestamp, source and
  event ID. Transitions require strictly increasing timestamps, so events with
  identical timestamps are not assigned an artificial order. They indicate
  temporal succession, not causation.
- The Stage 1 train/validation/test assignment is joined by `window_id` and is
  not recomputed.
- Labels remain in separate Parquet files. They are not joined into the feature
  table.
- Test data are not used to fit any preprocessing object in this stage. The
  rolling user history is a causal feature definition: at each timestamp it
  references only earlier windows, as would be available in sequential
  operation.

## Outputs

- `features/user_1h.parquet`, `user_4h.parquet`, `user_1d.parquet`
- `features/feature_columns.json`: explicit feature whitelist and metadata
  exclusions.
- `labels/window_labels_*.parquet`: unchanged Stage 1 label tables.
- `metadata/window_index_*.parquet`: window identity, timestamp and split.
- `splits/{1h,4h,1d}_{train,validation,test}.parquet`: engineered features
  partitioned using the unchanged Stage 1 split.
- `reports/stage2_report.json`: row counts, prevalence and methodological
  limitations.
- `manifest.json`: input and output inventory.

## Interpretation and limitations

- Novelty means first appearance in the available CERT observation history,
  not necessarily first appearance in the user's real working life.
- The email novelty key is the combined normalized To/Cc/Bcc string. It is
  deliberately conservative and does not parse individual recipients.
- Adjacent cross-modal transitions can miss a sequence when unrelated events
  intervene. They do not prove that one action caused another.
- A 30-window history spans different calendar durations for users with
  different activity rates. `history_days_since_last_active` makes this
  sparsity visible.
- Unlabelled windows remain positive-unlabelled observations, not confirmed
  benign examples.
- The chronological split may still place windows from one long incident in
  more than one partition. Incident-disjoint evaluation remains a separate
  sensitivity analysis.
- Stage 2 features are hypotheses to test, not guaranteed improvements. Feature
  ablations must compare Stage 1 and Stage 2 on the same window width, split,
  target and detector, without selecting configurations on test results.

Stage 2 intentionally does not create personal peer groups, LDAP-derived
context, dense zero-activity panels, or supervised target encodings. Those
would require additional eligibility assumptions or separate experiments.
