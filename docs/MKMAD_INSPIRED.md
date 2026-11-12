# MKMAD-inspired prototype for CERT r4.2

## Scientific status

This implementation is an **MKMAD-inspired research prototype**, not an exact
reproduction of Hu, Yuan, Zhang, and Mi, *Multimodal anomaly detection based on
multi-kernel fuzzy rough sets*, Information Fusion, DOI:
[10.1016/j.inffus.2026.104798](https://doi.org/10.1016/j.inffus.2026.104798).

The accessible publisher record exposes the abstract and high-level design
(modality-specific kernels, T-norm fusion, fuzzy rough approximations, and
granular outlier factors), but not the complete equations and algorithm details.
The implementation therefore adapts the published KFRAD fuzzy S/T approximation
operators to modality blocks. KFRAD reference implementation:
[wwwuyan/KFRAD](https://github.com/wwwuyan/KFRAD), Wu et al., IEEE Transactions
on Fuzzy Systems (2024), DOI [10.1109/TFUZZ.2024.3393710](https://doi.org/10.1109/TFUZZ.2024.3393710).

Do not cite this prototype as a paper-faithful MKMAD reproduction. Once the
complete MKMAD equations are available, compare them line by line with this
prototype and replace any differing approximation or granular outlier factor.

## Prototype design

1. Fit one Gaussian fuzzy similarity relation per modality:
   R_m(x, y) = exp(-||x_m - y_m||^2 / gamma_m).
   Each gamma_m is estimated from pairwise squared distances among sampled
   training reference rows only.
2. For each target modality m, fuse the other modality relations into a
   condition relation using one of three T-norms:
   - minimum: pointwise minimum;
   - product: pointwise product;
   - Lukasiewicz: max(sum(R_j) - (M - 1), 0).
3. Build a sparse k-neighbour graph over reference rows for each leave-one-
   modality-out condition relation.
4. Use the KFRAD fuzzy S- and T-operators to calculate sparse-anchor lower and
   upper approximation terms for the target modality's fuzzy granule.
5. Compute a KFRAD-style approximation accuracy and granule-cardinality/
   sparsity-weighted modality score. Average modality scores.

The reference graph is approximated using a deterministic sample of training
rows and a deterministic subset of anchors. The approximation is therefore
sparse and scalable relative to a dense all-pairs fuzzy rough computation, but
it is not algebraically identical to the full method in either KFRAD or MKMAD.

## CERT protocol

- Unit of analysis: user × calendar day.
- Target: observable_label by default; incident_label can be requested
  separately.
- Labels are never passed to model fitting.
- Per-modality preprocessing is fitted on train only.
- Kernel bandwidths and reference graphs use train only.
- Validation selects the scalar alert threshold.
- Test is used only for the locked final evaluation.
- The default five source modalities are logon, device, http, email, and file.
- Shared features can be included as an additional sixth block with
  --include-shared. This is a sensitivity variant because shared aggregates
  are derived from source events and can duplicate modality information.

## Run

Quick smoke-scale experiment:

~~~powershell
uv run python scripts/run_mkmad_inspired.py --targets observable_label --t-norms minimum product lukasiewicz --seeds 42 --max-reference-rows 500 --anchors 64 --neighbors 15 --batch-size 128 --output-dir results/cert_r4.2/mkmad_inspired_smoke
~~~

Initial main run:

~~~powershell
uv run python scripts/run_mkmad_inspired.py --targets observable_label --t-norms minimum product lukasiewicz --seeds 17 42 2025 --max-reference-rows 1000 --anchors 128 --neighbors 20 --batch-size 128 --output-dir results/cert_r4.2/mkmad_inspired_v1
~~~

Six-block sensitivity run:

~~~powershell
uv run python scripts/run_mkmad_inspired.py --targets observable_label --t-norms minimum product lukasiewicz --seeds 17 42 2025 --include-shared --max-reference-rows 1000 --anchors 128 --neighbors 20 --batch-size 128 --output-dir results/cert_r4.2/mkmad_inspired_shared_v1
~~~

Outputs:
- mkmad_inspired_summary.csv
- mkmad_inspired_manifest.json

The summary and manifest are local experiment artifacts and must not be
committed to Git.

## Interpretation

The three T-norms represent different assumptions about cross-modal support:
minimum is a conservative bottleneck, product penalizes weak support
multiplicatively, and Lukasiewicz becomes zero unless the combined support
exceeds its multi-input threshold. They are not expected to be interchangeable.

Compare against the existing early-fusion and unimodal baselines. Use validation
to select a T-norm and hyperparameters; do not select them using test AP. Report
all attempted configurations and seeds, including failures.

The prototype's score is a research hypothesis, not a guaranteed improvement.
In particular, the high CERT association of device presence may partly reflect
scenario construction. Report results separately by target and do not interpret
unlabelled rows as verified normal behaviour.
