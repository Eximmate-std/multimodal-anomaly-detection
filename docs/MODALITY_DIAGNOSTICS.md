# CERT modality diagnostics

This diagnostic pass studies the prepared CERT r4.2 user-day table before adding
new fusion algorithms. It is descriptive and exploratory; it does not modify
the prepared data or train a detector.

## Run

From the repository root:

```powershell
uv run python scripts/analyze_modality_diagnostics.py
```

Optional paths and settings:

```powershell
uv run python scripts/analyze_modality_diagnostics.py `
  --model-ready-dir data/processed/cert_r4.2/model_ready `
  --output-dir results/cert_r4.2/modality_diagnostics `
  --alert-rate 0.005 `
  --seed 42 `
  --distance-pairs 20000
```

The script reads `features/user_day.parquet`, `features/feature_columns.json`,
and the existing train/validation/test partitions. Exploratory composition and
feature-distribution summaries use train plus validation; the univariate screen
uses train-fitted empirical CDFs and validation labels. Test is reserved for the
final locked comparison. Results are written locally
under `results/cert_r4.2/modality_diagnostics/`; do not commit these outputs.

## Four diagnostic blocks

1. **Positive-day composition.** For both `observable_label` and
   `incident_label`, reports modality presence among positive and unlabelled
   user-days, source event counts, and observed modality-overlap patterns.
   Scenario-wise modality presence is reported for `observable_label` only,
   because `observable_scenarios` describes detailed observable matches rather
   than every day covered by a coarse incident interval. These summaries use
   train plus validation only. The odds ratio is descriptive, not causal.
2. **Feature distributions.** Reports zero rates, means, quantiles, median
   differences scaled by the unlabelled IQR, and rank-biserial effect sizes.
   "Unlabelled" must not be read as "verified normal".
3. **Univariate signal screen.** For each numeric feature, derives empirical
   upper-tail, lower-tail, and two-sided scores from the training partition
   only, then reports validation AP, ROC-AUC, and top-k metrics. Modality
   presence/absence indicators are screened separately. This is a ranking
   diagnostic, not a substitute for retraining multivariate models on genuine
   feature ablations. The test partition is not used in this exploratory screen.
4. **Early-fusion geometry.** Reports modality block sizes, each block's
   contribution to sampled squared Euclidean distances after the existing
   train-only standardization, highly correlated feature pairs, block-level
   correlations, and the effective rank of the multimodal correlation matrix.
   Geometry is computed from train only.

## Output files

- `observable_label_modality_presence.csv`
- `observable_label_positive_overlap_patterns.csv`
- `observable_label_scenario_modality_presence.csv`
- The corresponding three `incident_label_*.csv` files
- `feature_distributions.csv`
- `univariate_signal_screen.csv`
- `early_fusion_distance_contributions.csv`
- `early_fusion_high_correlations.csv`
- `early_fusion_block_correlations.csv`
- `modality_diagnostics_report.json`

## Interpretation cautions

- `observable_label=0` means no detailed observable event was matched to that
  user-day. It is not proof of benign behavior.
- `incident_label` is the coarser event-user/incident-interval overlap target.
  It does not claim every event in the interval is malicious.
- A modality's event count in the detailed ground truth is not the same as the
  number of positive user-days containing that modality. The overlap tables
  explicitly calculate the latter.
- Standardization gives numeric features comparable marginal scales; it does
  not equalize their predictive information. Distance contributions also depend
  on feature count and correlation.
- A large univariate score can reflect CERT scenario construction or labeling
  conventions. It does not by itself establish a generalizable UEBA signal.
