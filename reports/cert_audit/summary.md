# CERT r4.2 audit report

- Project root: `D:\Magestry\multimodal-anomaly-detection`
- CERT root: `D:\Magestry\multimodal-anomaly-detection\data\raw\cert\r4.2`
- Output directory: `D:\Magestry\multimodal-anomaly-detection\reports\cert_audit`
- Total runtime: **4.9 min**

## Ground truth

- Incidents in release 4.2: **70**
- Resolved detail files: **70**
- Unresolved detail files: **0**

| Scenario | Incidents | Unique users | Median duration, hours |
|---|---:|---:|---:|
| 1 | 30 | 30 | 148.50 |
| 2 | 30 | 30 | 1348.54 |
| 3 | 10 | 10 | 33.82 |

## Detailed observable events

| Modality | Detail records | Unique IDs |
|---|---:|---:|
| device | 2,785 | 2,785 |
| email | 470 | 470 |
| file | 10 | 10 |
| http | 3,860 | 3,860 |
| logon | 198 | 198 |

## Source CSV profiles

| Source | Rows | Users | PCs | Malformed | Date errors | Matched IDs | Missing IDs | Matched records | Missing records | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logon | 854,859 | 1,000 | 1,003 | 0 | 0 | 198 | 0 | 198 | 0 | 5.6 sec |
| device | 405,380 | 265 | 971 | 0 | 0 | 2,785 | 0 | 2,785 | 0 | 2.3 sec |
| http | 28,434,423 | 1,000 | 1,000 | 0 | 0 | 3,860 | 0 | 3,860 | 0 | 4.3 min |
| email | 2,629,979 | 1,000 | 1,000 | 0 | 0 | 470 | 0 | 470 | 0 | 24.9 sec |
| file | 445,581 | 264 | 956 | 0 | 0 | 10 | 0 | 10 | 0 | 3.6 sec |

## Auxiliary files

| Source | Snapshot | Rows | Users | Malformed |
|---|---|---:|---:|---:|
| ldap | 2009-12 | 1,000 | 1,000 | 0 |
| ldap | 2010-01 | 1,000 | 1,000 | 0 |
| ldap | 2010-02 | 989 | 989 | 0 |
| ldap | 2010-03 | 982 | 982 | 0 |
| ldap | 2010-04 | 980 | 980 | 0 |
| ldap | 2010-05 | 974 | 974 | 0 |
| ldap | 2010-06 | 968 | 968 | 0 |
| ldap | 2010-07 | 961 | 961 | 0 |
| ldap | 2010-08 | 947 | 947 | 0 |
| ldap | 2010-09 | 934 | 934 | 0 |
| ldap | 2010-10 | 918 | 918 | 0 |
| ldap | 2010-11 | 906 | 906 | 0 |
| ldap | 2010-12 | 890 | 890 | 0 |
| ldap | 2011-01 | 878 | 878 | 0 |
| ldap | 2011-02 | 868 | 868 | 0 |
| ldap | 2011-03 | 857 | 857 | 0 |
| ldap | 2011-04 | 846 | 846 | 0 |
| ldap | 2011-05 | 845 | 845 | 0 |
| psychometric |  | 1,000 | 1,000 | 0 |

## Warnings

- Total warnings: **0**
- Warning examples saved: **0**
- Maximum saved examples: **5000**

## Interpretation notes

- Incident intervals are not automatically event-level labels.
- An ID match establishes correspondence with a detailed observable record, not necessarily maliciousness.
- A metadata mismatch means that user, PC or timestamp differs between the two representations.
- Multiple detail records may refer to the same event ID. The report therefore distinguishes records from unique IDs.
- Multiple occurrences of a matched ID in the raw source are counted separately.
- Psychometric attributes should be treated separately from operationally available telemetry.
- LDAP snapshots should be joined using only information available at or before the event time.
- Raw source data is not modified by this script.
