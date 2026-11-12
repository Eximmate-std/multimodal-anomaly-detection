# CERT r4.2 — Ground Truth Validation

## Overall results

- Observable records: **7,323**
- Matched records: **7,323**
- Events attributed to another account: **50**
- Detail/source user mismatches: **0**
- Detail/source PC mismatches: **0**
- Timestamp parsing errors: **0**
- Detail/source timestamp mismatches: **0**
- Events outside incident intervals: **0**
- Events without matching incident interval: **0**

## Results by scenario

| scenario | observable_records | distinct_incident_users | distinct_event_users | events_by_other_accounts | detail_source_user_mismatches | detail_source_pc_mismatches | timestamp_parse_errors | detail_source_timestamp_mismatches | events_outside_incident_interval | events_without_interval |
| -------- | ------------------ | ----------------------- | -------------------- | ------------------------ | ----------------------------- | --------------------------- | ---------------------- | ---------------------------------- | -------------------------------- | ----------------------- |
| 1        | 345                | 30                      | 30                   | 0                        | 0                             | 0                           | 0                      | 0                                  | 0                                | 0                       |
| 2        | 6765               | 30                      | 30                   | 0                        | 0                             | 0                           | 0                      | 0                                  | 0                                | 0                       |
| 3        | 213                | 10                      | 12                   | 50                       | 0                             | 0                           | 0                      | 0                                  | 0                                | 0                       |

## Interpretation notes

- Events attributed to another account are not automatically metadata mismatches.
- Detail/source mismatches indicate disagreement between the observable file and the original source CSV.
- Events outside incident intervals require manual inspection before choosing a labeling strategy.
- Events inside an incident interval are not automatically malicious.
- This report does not assign new anomaly labels.
