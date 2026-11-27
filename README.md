# Auditing and Repairing Gaussian Privacy

This repository reproduces finite-sample privacy auditing and isotropic noise repair for Gaussian query releases with unknown covariance. It provides executable methods, deterministic synthetic workloads, independent calibration experiments, numerical regression checks, and trial-level results.

Authors: Lei Chen, Cemil Emre Yavas, and Nancy R. Mead. Correspondence: cemil@fairesresearch.org.

## Contents

- `gaussian_audit.py`: Gaussian privacy profiles, confidence bounds, workload generators, global-scalar repair, concentration-based spectral repair, virtual-noise grid repair, and a feasible-endpoint covariance solver.
- `review_methods.py`: norm-aware directional repair and its fixed-allocation hybrid with spectral repair.
- `run_review_validation.py`: the final benchmark, rotated workloads, confidence-allocation comparison, and direct repair-coverage experiment.
- `wishart_reference.py`: high-precision evaluation of the finite-dimensional largest-Wishart-eigenvalue distribution, validation checks, and precomputed spectral coefficients.
- `run_wishart_comparison.py`: finite-Wishart spectral and hybrid methods on calibration draws matched to the final benchmark.
- `run_review_runtime.py`: timing of the corrected solver and final repair methods.
- `run_service_case.py`: a histogram service with deliberately shared and cloned randomness, fresh corrected deployment releases, and a neighboring-dataset event test.
- `run_experiments.py`, `run_validation.py`: the initial comparison, confidence-coverage, assumption, and confidence-level studies.
- `analyze_review.py`, `analyze_results.py`: numerical summaries and uncertainty intervals for the final and initial studies, respectively.
- `test_gaussian_audit.py`, `test_review_regressions.py`: mathematical, statistical, and numerical checks.
- `data/`, `results/`, `summaries/`: synthetic service records, recorded trial-level outputs, and numerical summaries.
- `requirements.txt`, `LICENSE`, `CITATION.cff`: pinned dependencies, MIT license, and software citation metadata.

## Installation

The recorded environment used Python 3.12.1. Python 3.12 and the pinned package versions are recommended. Computation uses CPU linear algebra and runs on macOS, Linux, or Windows with compatible Python packages. Run these commands from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_gaussian_audit.py test_review_regressions.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The parallel experiment runners default to ten worker processes and one numerical-library thread per worker. Set `--workers` to the available CPU cores. Per-trial seeds make results independent of scheduling. The runtime experiment runs serially with one numerical-library thread. Finite-Wishart coefficient calculation uses three workers by default and arbitrary-precision arithmetic.

## Reproduce the final experiments

These commands place new trial outputs in `reproduced/` and their summaries in `reproduced-summaries/`:

```sh
python run_review_validation.py --suite all --repetitions 500 --workers 10 --output reproduced
python run_review_runtime.py --output reproduced
python run_service_case.py --repetitions 200 --deployment-draws 5000 --workers 10 --output reproduced
python wishart_reference.py --workers 3 --output reproduced
python run_wishart_comparison.py --repetitions 500 --workers 10 --quantiles reproduced/wishart_quantiles.csv --output reproduced --summary-output reproduced-summaries
python analyze_review.py --results reproduced --output reproduced-summaries
```

The finite-Wishart coefficients depend only on dimension, calibration size, and the chosen failure probability. To reuse the included precision-checked table, pass `--quantiles results/wishart_quantiles.csv` to the comparison command. To run its distributional validation checks separately:

```sh
python wishart_reference.py --validate-only --output reproduced
```

A short paired execution check uses the same replication count for both benchmark runners:

```sh
python run_review_validation.py --suite main --repetitions 2 --workers 2 --output smoke-results
python run_wishart_comparison.py --repetitions 2 --workers 2 --quantiles results/wishart_quantiles.csv --output smoke-results --summary-output smoke-summaries
python run_service_case.py --repetitions 2 --deployment-draws 100 --workers 2 --output smoke-results
```

The rotated, allocation, and coverage suites have fixed replication counts. Run them separately with `--suite rotated`, `--suite allocation`, or `--suite coverage`. `analyze_review.py` requires all four final validation CSVs; it additionally summarizes runtime and service files when present. `run_wishart_comparison.py --summarize-only --output results --summary-output summaries` regenerates the finite-Wishart comparisons from saved trials.

| Final suite | Independent calibration trials | Design |
| --- | ---: | --- |
| `review_main.csv` | 48,000 | Four workloads, eight covariance families, three sample sizes, 500 replications per cell; nine methods share each draw |
| `review_rotated.csv` | 3,600 | Dimensions 16, 32, 64; sample sizes 4d and 16d; three spectrum parameters; 200 replications per cell |
| `review_allocation.csv` | 12,800 | Four workloads, eight families, sample sizes 512 and 2,048; 200 replications per cell |
| `review_repair_coverage.csv` | 18,000 | One sensitivity direction, covariance 0.5I, nine dimension/sample-size cells, 2,000 replications per cell |
| `review_wishart.csv` | 48,000 matched draws | Two additional methods on the same draws as `review_main.csv` |
| `review_runtime.csv` | 100 timing replications | Fifty measured replications at each of two sizes, after two warm-ups; five methods per replication |
| `service.csv` | 1,200 | Three randomness configurations and two sample sizes; 5,000 fresh deployment releases per calibration trial |

The six million service deployment releases are grouped by calibration trial. Uncertainty for aggregate service error ratios is computed across the 1,200 independent calibration trials, preserving that grouping. `service_witness.csv` separately records 20,000 releases from each of two neighboring datasets.

## Initial studies

The retained initial studies establish confidence-bound behavior, compare virtual-noise repair with earlier scalar/hybrid methods, and examine assumption violations. Their recorded outputs precede the norm-aware refinement and corrected root solver. The final repair and runtime comparisons use the new `review_` files. Reexecuting the initial runners uses the current numerical helpers, so timings and boundary-level numerical values can differ from their retained records.

```sh
python run_experiments.py --suite all --repetitions 500 --coverage-repetitions 2000 --workers 10 --output reproduced-initial
python run_validation.py --suite all --repetitions 500 --workers 10 --output reproduced-initial
python analyze_results.py --results reproduced-initial --output reproduced-initial-summaries
```

The initial files contain 48,000 primary trials (`main.csv`), 48,000 independently seeded validation trials (`validation.csv`), 54,000 confidence-bound coverage trials (`coverage.csv`), 25,600 confidence-level sensitivity trials (`alpha.csv`), 9,000 model checks (`misspec.csv`), and 100 timing replications (`runtime.csv`). Each script writes metadata for its selected suites; invoking it again replaces that script's metadata file. Use `--suite all` to preserve one complete metadata record per runner.

## Workloads and covariance designs

Each workload matrix contains the attainable add/remove-one neighboring changes as columns, normalized so the largest column norm is one.

| Workload | Released coordinates | Directions | Construction |
| --- | ---: | ---: | --- |
| Histogram | 32 | 32 | Individual bins |
| Prefix | 32 | 32 | Cumulative histogram queries |
| Tree | 63 | 32 | Six binary interval levels |
| Binary moments | 21 | 64 | Six signed binary attributes and fifteen pairwise products |

Covariance families are safely over-noised independent releases, independent releases at the target boundary, shared noise with correlations 0.5 and 0.9, paired correlation 0.9, autoregressive correlation 0.8, alternating-sign shared correlation 0.9, and exactly shared rank-one noise. Marginal variances equal one except in the safely over-noised control. Calibration sizes are 128, 512, and 2,048. Summaries report all families, the two independent controls, and the six correlation-fault families separately.

Rotated experiments generate an orthogonal eigenbasis, a geometric eigenvalue spectrum with endpoint ratio 10, 100, or 10,000, then rescale the covariance to unit diagonal. The recorded `condition` field is this **pre-standardization spectrum parameter**, not the condition number of the resulting correlation matrix. Each cell generates `4d` random sensitivity directions with heterogeneous lengths between 0.05 and 1; the first length is one. Geometry is generated before and independently of calibration observations.

The allocation experiment compares predeclared norm-aware confidence-budget shares 0.1, 0.5, and 0.9. It reports all three allocations. The deployed default is the fixed 0.5 allocation.

## Model and privacy accounting

Calibration transcripts and future original deployment noise must be independent draws from a multivariate Gaussian distribution with fixed covariance. Coordinate dependence within a transcript is allowed. The noise law and any constant mean offset must be independent of the private dataset. Complete released transcripts and all allowed sensitivity directions are required. Calibration is public; only the corrected release is exposed during protected deployment.

For normalized covariance `R` and sensitivity matrix `V`, the score is

```text
q = max_j V[:,j].T @ inverse(R) @ V[:,j]
```

Adding normalized isotropic variance `tau` replaces `R` by `R + tau I`. The target is `q <= 1`. Positive-definite covariance inference requires `n > d`; the exact directional pivot has `n-d` degrees of freedom. Singular or numerically unusable inverses are treated conservatively. Rank-one noise is evaluated through positive repair and the analytic fallback.

The repair comparisons use `(epsilon, delta_total) = (1, 10^-5)` and calibration failure probability `alpha = 10^-6`, with

```text
delta_internal = (delta_total - alpha) / (1 - alpha)
mu_internal = mu_for_dp(1, delta_internal)
sigma0_squared = 1 / mu_internal**2
```

Conditional on a successful calibration event, the repaired mechanism satisfies the internal Gaussian target. Including calibration randomness increases the failure parameter by at most `alpha * (1-delta_internal)`, recovering the total target. `alpha` is a calibration-event probability, distinct from differential-privacy `delta`. A zero empirical failure count cannot establish a probability as small as `10^-6`; that guarantee comes from the model and proof.

Direct repair coverage uses one direction, covariance `0.5I`, and `alpha = 0.05`, a setting where the repair-failure event has probability 0.05. The initial coverage study checks each one-sided confidence bound at level 0.05; combining those bounds yields at least 90% joint coverage, not 95%.

The initial misspecification suite includes a Gaussian comparison, a same-covariance point-mass mixture, and dependent calibration reruns. The mixture has a noiseless atom of mass 0.01 and therefore leaks at least that mass for a nonzero neighboring shift despite its covariance. Dependent reruns violate calibration independence while preserving Gaussian marginals.

## Methods, numerical safeguards, and output units

Final benchmark method names are:

- `global_scalar`: converts the upper confidence bound on maximum Mahalanobis sensitivity using the largest Euclidean sensitivity norm.
- `norm_aware`: retains each direction's Euclidean norm in the repair expression before taking the maximum.
- `spectral`: uses the analytic Gaussian singular-value concentration bound and solves for sufficient isotropic repair.
- `old_hybrid`: combines global-scalar and concentration-spectral repair with a fixed 50:50 confidence allocation.
- `hybrid`: combines norm-aware and concentration-spectral repair with the same allocation.
- `finite_spectral`, `finite_hybrid`: replace the concentration coefficient by a precision-checked numerical upper quantile of the finite Wishart law.
- `replay`: searches a predeclared virtual Gaussian augmentation grid with candidate-wise confidence adjustment.
- `plugin`: treats sample covariance as population covariance.
- `oracle`: solves using the known generating covariance, used only for evaluation.
- `fallback`: adds one unit of independently generated Gaussian variance.

The initial studies use `scalar` for global-scalar repair and `hybrid` for the earlier hybrid; `bonferroni` denotes virtual-grid repair with additional direction-wise adjustment.

The root solver retains every positive eigenvalue and every nonzero sensitivity projection at a nonpositive denominator. Bisection maintains and returns a feasible upper endpoint using a scale-relative stopping condition. Regression cases cover small required variances, tiny positive eigenvalues, singular projections, and norm-aware domination/equality identities. Standard floating-point calculations are not formal interval-arithmetic certificates.

`wishart_reference.py` implements the exact finite-dimensional distribution through incomplete-gamma recurrences and a pivoted Pfaffian, following Marco Chiani, *Journal of Multivariate Analysis* 129 (2014), 69–81, DOI `10.1016/j.jmva.2014.04.002`. Production coefficients are evaluated at 200 decimal digits and checked at 300 digits. Quantile brackets, CDF values, and precision differences are retained in `wishart_quantiles.csv`; validation identities and independent Monte Carlo checks are recorded in `wishart_validation.json`. These are numerical evaluations of an exact law, not interval-certified probabilities or asymptotic approximations.

`tau` is added variance per released coordinate, and `trace_mse = trace(R) + d*tau`, both in normalized units. Multiply by `sigma0_squared` for physical query units. Service `mse_predicted` and `mse_observed` are already in squared count units. `unsafe` records `q_after > 1 + 10^-8`, allowing for roundoff at an oracle boundary. Final comparison files use `q_after`; initial files may use `q_repaired`. CSV infinity values denote an unbounded or rank-deficient calculation and must be handled explicitly.

Method rows sharing workload, family, sample size, replication, and seed use the same calibration draw. Paired confidence intervals concern Monte Carlo uncertainty in fixed benchmark means; they stratify by workload and covariance family. They do not quantify uncertainty over an unspecified population of mechanisms. Coverage intervals are exact Clopper–Pearson intervals within fixed cells. The plug-in severity summary reports score, Gaussian failure-probability ratio, and required epsilon among unsafe trials.

## Seeds and reproducibility

All data are synthetic and generated by the included scripts. `data/service_records.csv` contains 600 deterministic records used by the service case. Trial seeds are recorded, with separate seed families for the initial, final, rotated, allocation, coverage, runtime, and service experiments. Finite-Wishart comparisons deliberately reuse the final benchmark seeds to permit paired comparisons. NumPy `default_rng` supplies the random draws.

Results reproduce to floating-point tolerances across compatible numerical-library backends. CSV files generally retain twelve significant digits. For finite values, relative tolerance `10^-8` and absolute tolerance `10^-10` are useful comparison thresholds; treat infinities separately. Timings and metadata vary by execution environment. Numerical regression tests additionally check feasibility at small variance scales where a fixed absolute comparison tolerance would conceal errors.

## License and citation

The software and included synthetic results are distributed under the MIT license in `LICENSE`. `CITATION.cff` supplies citation metadata and author ORCIDs.
