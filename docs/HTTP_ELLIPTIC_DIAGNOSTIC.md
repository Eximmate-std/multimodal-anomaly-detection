# HTTP + Elliptic Envelope diagnostic

This diagnostic investigates the unexpectedly strong HTTP-only Elliptic Envelope
result on CERT r4.2 Stage 2. It is an exploratory analysis, not a new model-selection
step and not evidence that unlabeled windows are benign.

## Run

From the repository root:

```powershell
uv run python scripts/analyze_http_elliptic.py
```

The default run evaluates 1d, 4h, and 1h windows with seeds 17, 42, and 2025.
A smaller smoke run is:

```powershell
uv run python scripts/analyze_http_elliptic.py `
    --windows 1d `
    --seeds 42
```

## Outputs

Written under `results/cert_r4.2/http_elliptic_diagnostic/`:

- `http_elliptic_metrics.csv`: validation/test AP, ROC-AUC, threshold and exact top-k metrics.
- `http_elliptic_<window>_<split>_seed<seed>.parquet`: one row per evaluated window,
  including raw HTTP features, anomaly score, rank, labels and post-hoc scenario metadata.
- `http_elliptic_scenario_breakdown.csv`: test positives and top-k detections by scenario.
- `http_feature_audit.csv`: missingness, constants, group summaries, Mann-Whitney
  statistics and rank-biserial effects for each HTTP feature.
- `http_feature_spearman_<window>.csv`: feature dependence matrix.
- `http_elliptic_manifest.json`: versions, configuration, provenance and run status.

Scenario/incident metadata are joined only after scoring and are never passed to
preprocessing or model fitting. The script verifies that metadata labels align
with the experiment loader's labels. The model uses the HTTP feature block only.

## Interpretation cautions

- `observable_label=0` means no detailed observable was mapped to that window;
  it does not establish benign behavior.
- Scenario counts can overlap if a window contains observables from multiple scenarios.
- The fixed top-k budget is applied independently to each split. It is a ranking
  diagnostic, not a threshold calibrated to a production alert stream.
- Mann-Whitney p-values are uncorrected exploratory statistics. Effect sizes and
  distributions matter more than isolated p-values with large sample sizes.
- Scenario analysis is post-hoc; do not add scenario, incident IDs, window IDs,
  timestamps, or labels to the model feature matrix.
