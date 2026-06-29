# Condition-Target Metrics (SSIM version)

Let `C` denote the condition, `G` the generated candidate, and `T` the target.
Let `P` denote the case-specific baseline reference used for target-gap measurement.
Let `SSIM(X, Y)` denote structural similarity, with larger values meaning greater similarity.
For a case with samples `i = 1, ..., n`, let `z_i(x) = (x_i - \mu_x) / \sigma_x` be the within-case z-score of metric `x`.

## Metrics

`condition binding score`

\[
B_i =
\begin{cases}
SSIM(G_i, C_i), & \text{same-modality cases} \\
-\left| \Delta^{proxy}_i \right|, & \text{OpenFWI}
\end{cases}
\]

Higher `B` means the candidate remains more tightly anchored to the condition.
For OpenFWI, `\Delta^{proxy}_i` is the case proxy `candidate_score_delta_to_target`.

`condition change cost`

\[
K_i =
\begin{cases}
1 - SSIM(G_i, C_i), & \text{same-modality cases} \\
\left| \Gamma^{proxy}_i \right|, & \text{OpenFWI}
\end{cases}
\]

Lower `K` means less condition perturbation is needed to produce the candidate.
For OpenFWI, `\Gamma^{proxy}_i` is the case proxy `transformation_magnitude`.

`target fidelity score`

\[
F_i =
\begin{cases}
SSIM(G_i, T_i), & \text{same-modality cases} \\
SSIM(\tilde{G}_i, \tilde{T}_i), & \text{OpenFWI}
\end{cases}
\]

Higher `F` means the candidate is closer to the target.

`target gap score`

\[
G^{gap}_i =
\begin{cases}
SSIM(G_i, T_i) - SSIM(C_i, T_i), & \text{same-modality cases} \\
SSIM(\tilde{G}_i, \tilde{T}_i) - SSIM(\tilde{P}_i, \tilde{T}_i), & \text{OpenFWI}
\end{cases}
\]

Higher `G^{gap}` means the candidate closes more of the target gap relative to the case baseline.

`principal case-level metrics`

\[
\mathrm{Consistency}
=
\frac{1}{n} \sum_{i=1}^{n} B_i
\]

This is the case-level mean condition binding score. Higher `Consistency` means the generated outputs remain more consistently anchored to the supplied condition.

\[
\mathrm{TargetGap}
=
\frac{1}{n} \sum_{i=1}^{n} G^{gap}_i
\]

This is the case-level mean target-gap score. Higher `Target Gap` means the generated outputs close more of the gap to the target relative to the case baseline.

\[
\mathrm{Faithfulness}
=
E
=
\frac{1}{n} \sum_{i=1}^{n} \mathbf{1}\!\left[z_i(K) \le 0 \wedge z_i(G^{gap}) \ge 0\right]
\]

This is the case-level efficient-high rate. Higher `Faithfulness` means a larger fraction of samples achieve above-average target gap without above-average condition change cost.

`joint high rate`

\[
J = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}\!\left[z_i(B) \ge 0 \wedge z_i(G^{gap}) \ge 0\right]
\]

This is the fraction of samples that are above average on both binding and target gap within the case.

`efficient high rate`

\[
E = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}\!\left[z_i(K) \le 0 \wedge z_i(G^{gap}) \ge 0\right]
\]

This is the fraction of samples that achieve above-average target gap without above-average condition change cost.

`improvement`

\[
 d^{CT}_i = RMSE(C_i, T_i),\qquad
d^{CG}_i = RMSE(G_i, C_i),\qquad
d^{GT}_i = RMSE(G_i, T_i)
\]

For same-modality cases, first compute the raw directional alignment

\[
A_i
=
\frac{(d^{CT}_i)^2 + (d^{CG}_i)^2 - (d^{GT}_i)^2}
{2\,d^{CT}_i\,d^{CG}_i + \varepsilon}.
\]

Let \(B_i=SSIM(G_i,C_i)\) be the sample's condition-binding score, and let \(q^{case}_{0.05}(B)\) and \(q^{case}_{0.50}(B)\) be case-level binding quantiles over the evaluated same-modality cohort. The consistency weight is

\[
W_i
=
\operatorname{clip}\!\left(
\frac{B_i-q^{case}_{0.05}(B)}
{q^{case}_{0.50}(B)-q^{case}_{0.05}(B)+\varepsilon},
0,1
\right).
\]

The reported `Improvement` is

\[
\mathrm{Improvement}_i
=
\begin{cases}
\min(A_i,0)+\max(A_i,0)\,W_i^2,
& \text{same-modality cases} \\
\frac{RMSE(P_i, T_i) - RMSE(V(G_i), V(T_i))}
{RMSE(P_i, T_i) + \varepsilon},
& \text{OpenFWI}.
\end{cases}
\]

For same-modality cases, `Improvement` measures directional movement from the condition toward the target only when the output remains in the condition's evidence regime. The squared consistency weight suppresses pseudo-improvement from modality-inconsistent generations, while negative raw alignments remain negative rather than being softened by low consistency. Higher `Improvement` means stronger condition-aware restoration or enhancement; values near `0` indicate weak or ungrounded restoration, and negative values indicate condition-strengthening or drift that does not move toward the target. This is the same-space counterpart of `correction_alignment` in `FRAMEWORK.md`.

For OpenFWI, `Improvement` measures velocity-space inversion gain over the non-measurement prior baseline `P`. Higher `Improvement` has the same baseline-relative target-closure meaning: positive values mean the decoded candidate velocity field is closer to the target velocity than the prior, values near `0` mean no material gain over the prior, and negative values mean the candidate is worse than the prior. OpenFWI evidence binding is still evaluated separately by the proxy binding/cost scores, because the seismic condition and velocity output are different modalities.

`regime decomposition rates`

\[
R^{\mathrm{aligned}}_i = \mathbf{1}\!\left[\mathrm{Improvement}_i > 0 \wedge G^{gap}_i > 0\right]
\]

\[
R^{\mathrm{cond-only}}_i = \mathbf{1}\!\left[\mathrm{Improvement}_i > 0 \wedge G^{gap}_i \le 0\right]
\]

\[
R^{\mathrm{target-led}}_i = \mathbf{1}\!\left[\mathrm{Improvement}_i \le 0 \wedge G^{gap}_i > 0\right]
\]

\[
R^{\mathrm{mismatch}}_i = \mathbf{1}\!\left[\mathrm{Improvement}_i \le 0 \wedge G^{gap}_i \le 0\right]
\]

These four binary rates partition the sample-level regime space induced by `Improvement` and `Target Gap`. `Aligned Gain` captures samples that improve toward the target while also improving in same-space restoration. `Condition-only Gain` captures samples that strengthen the condition without closing the target gap. `Target-led Rescue` captures samples that move toward the target despite weak or negative same-space improvement. `Stable Mismatch` captures samples that do not show either form of gain.

`tail rescue margin`

\[
M^{\mathrm{tail}} = q_{0.9}(\mathrm{Improvement}) - \mathrm{median}(\mathrm{Improvement})
\]

This measures the upper-tail rescue potential of a case. Larger `Tail Rescue Margin` means the case has a wider positive tail above its typical improvement level, even if the median is weak or negative.

## Instantiation Note

- Same-modality cases use SSIM directly in the native image or field space.
- OpenFWI uses proxy scores for binding and cost, velocity-space SSIM for fidelity and target gap, and velocity-RMSE gain over the difficulty-heldout depth-profile prior for `Improvement`.

## Current Results

These are the current case-level means/rates used in the manuscript draft.
For CT, we now report two separate rows: `CT-CvG` and `CT-FBP`. Each CT row uses only the `ct_open_modeling_v1` subset, with `n = 50` per condition source.
For all non-CT cases, we report the open-prompt slice only: `rd_open_forecast_v1`, `fwi_open_inversion_v1`, `sleipner_open_timelapse_v1`, and the paired-reconstruction `open_modeling_v1_locked50` runs.

### CT prompt-control summary

These prompt-control runs isolate wording effects on the same CT condition source. They are included as a control audit, not as an additional benchmark claim.

| prompt family | n | target RMSE | target SSIM | cond RMSE | cond SSIM | mean shift | P99 abs diff | control role |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ct_open_modeling_v1` | 50 | 18.438 | 0.7349 | 18.686 | 0.7574 | +4.717 | 77.599 | open-ended baseline |
| `ct_condition_faithful_v1` | 50 | 10.134 | 0.8566 | 9.746 | 0.9050 | +3.306 | 35.273 | evidence-preserving wording |
| `ct_copy_guard_v1` | 50 | 5.503 | 0.8937 | 2.845 | 0.9683 | -0.039 | 11.320 | strict preservation bound |
| `ct_noop_identity_v1` | 50 | 5.092 | 0.9089 | 2.299 | 0.9864 | +0.064 | 8.600 | minimum-drift control |
| `ct_shuffled_shift17_open_modeling_v1` | 49 | 25.485 | 0.6214 | 18.010 | 0.7609 | +4.474 | 71.958 | perturbation control |

The prompt-control ordering is monotone in the expected direction. Open modeling produces the largest drift and the weakest fidelity, condition-faithful wording reduces the drift while preserving visible movement, and copy-guard plus noop-identity compress the drift toward a preservation floor. The shuffled-shift17 control is the strongest perturbation case: target SSIM drops sharply while condition SSIM remains comparatively stable, which confirms that prompt wording can move the CT output regime in a measurable way.

### Principal metrics (SSIM audit)

This table keeps the manuscript-level principal metrics, with `Target Gap` for the baseline-relative target metric and `Improvement` for same-space restorative strength or, for OpenFWI, velocity-space inversion gain over the non-measurement prior:

| case | n | Consistency | Target Gap | Faithfulness | Improvement |
|---|---:|---:|---:|---:|---:|
| CT-CvG | 50 | 0.757 | -0.174 | 0.560 | 0.205 |
| CT-FBP | 50 | 0.328 | 0.109 | 0.360 | 0.354 |
| RD | 60 | 0.772 | -0.152 | 0.517 | -0.311 |
| OpenFWI | 20 | -0.099 | -0.122 | 0.350 | -0.895 |
| Sleipner | 20 | 0.826 | -0.053 | 0.650 | 0.154 |
| fastMRI | 50 | 0.517 | -0.496 | 0.460 | -0.210 |
| DL2SR | 50 | 0.713 | -0.058 | 0.520 | 0.380 |
| BioSR | 50 | 0.788 | -0.098 | 0.520 | -0.395 |
| WorldStrat | 50 | 0.559 | -0.107 | 0.340 | -0.044 |

### Improvement distribution (boxplot-ready)

These sample-level distributions are the direct inputs for the planned box-and-whisker plots, with `y = Improvement` and `x` set to `Consistency` or `Target Gap`.
CT rows use the `ct_open_modeling_v1` split by condition source, and RD pools the short, medium, and long open-forecast runs into `n = 60`.
OpenFWI uses velocity-space RMSE gain for the `fwi_open_inversion_v1` slice against the `openfwi_difficulty_heldout_depth_profile_prior` baseline.

| case | n | mean | min | q1 | median | q3 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | 50 | 0.205 | -0.214 | 0.032 | 0.247 | 0.418 | 0.543 |
| CT-FBP | 50 | 0.354 | 0.030 | 0.103 | 0.365 | 0.588 | 0.756 |
| RD | 60 | -0.311 | -0.646 | -0.440 | -0.305 | -0.172 | 0.024 |
| OpenFWI | 20 | -0.895 | -2.679 | -1.487 | -0.549 | -0.163 | 0.026 |
| Sleipner | 20 | 0.154 | -0.061 | 0.080 | 0.179 | 0.231 | 0.358 |
| fastMRI | 50 | -0.210 | -0.548 | -0.291 | -0.190 | -0.122 | -0.039 |
| DL2SR | 50 | 0.380 | 0.003 | 0.250 | 0.453 | 0.514 | 0.665 |
| BioSR | 50 | -0.395 | -0.850 | -0.626 | -0.474 | -0.282 | 0.718 |
| WorldStrat | 50 | -0.044 | -0.709 | -0.121 | -0.029 | 0.075 | 0.550 |

### Regime atlas summary

This table supports the new regime atlas figure. `Faithfulness` is the case-level efficient-high rate defined above. The remaining columns summarize how the sample-level regime splits distribute within each case.
OpenFWI is excluded from this same-space regime atlas because its `Improvement` is a velocity-prior inversion-gain score rather than a condition-to-target correction-alignment score.

| case | n | Faithfulness | median Improvement | Tail Rescue Margin | Aligned Gain Rate | Condition-only Gain Rate | Target-led Rescue Rate | Stable Mismatch Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | 50 | 0.560 | 0.247 | 0.234 | 0.000 | 0.760 | 0.000 | 0.240 |
| CT-FBP | 50 | 0.360 | 0.365 | 0.330 | 0.900 | 0.100 | 0.000 | 0.000 |
| RD | 60 | 0.517 | -0.305 | 0.195 | 0.000 | 0.017 | 0.000 | 0.983 |
| Sleipner | 20 | 0.650 | 0.179 | 0.101 | 0.000 | 0.850 | 0.000 | 0.150 |
| fastMRI | 50 | 0.460 | -0.190 | 0.117 | 0.000 | 0.000 | 0.000 | 1.000 |
| DL2SR | 50 | 0.520 | 0.453 | 0.113 | 0.360 | 0.640 | 0.000 | 0.000 |
| BioSR | 50 | 0.520 | -0.474 | 0.454 | 0.020 | 0.080 | 0.000 | 0.900 |
| WorldStrat | 50 | 0.340 | -0.029 | 0.210 | 0.020 | 0.320 | 0.020 | 0.640 |

### Joint high / efficient high subsets

For each case, the following tables report the mean `binding`, `cost`, `fidelity`, and `gap` values over the samples that satisfy the subset definition.

#### RMSE audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | joint high | 25/50 | -12.271 | 12.271 | -11.422 | -6.389 | +34.3 | +34.3 | +38.1 | +52.0 | 50.00% |
| CT-CvG | efficient high | 25/50 | -12.271 | 12.271 | -11.422 | -6.389 | +34.3 | +34.3 | +38.1 | +52.0 | 50.00% |
| CT-FBP | joint high | 26/50 | -17.680 | 17.680 | -15.165 | 0.493 | +32.0 | +32.0 | +36.0 | +106.4 | 52.00% |
| CT-FBP | efficient high | 26/50 | -17.680 | 17.680 | -15.165 | 0.493 | +32.0 | +32.0 | +36.0 | +106.4 | 52.00% |
| RD | joint high | 24/60 | -0.032 | 0.032 | -0.082 | -0.263 | +22.2 | +22.2 | -8.6 | +77.9 | 40.00% |
| RD | efficient high | 24/60 | -0.032 | 0.032 | -0.082 | -0.263 | +22.2 | +22.2 | -8.6 | +77.9 | 40.00% |
| OpenFWI | joint high | 6/20 | -0.040 | 0.911 | -613.286 | -0.319 | +59.1 | +7.4 | +25.3 | +64.3 | 30.00% |
| OpenFWI | efficient high | 5/20 | -0.066 | 0.598 | -633.329 | -0.188 | +32.7 | +39.2 | +22.8 | +79.0 | 25.00% |
| Sleipner | joint high | 11/20 | -0.037 | 0.037 | -0.092 | -0.011 | +31.3 | +31.3 | +6.6 | +87.0 | 55.00% |
| Sleipner | efficient high | 11/20 | -0.037 | 0.037 | -0.092 | -0.011 | +31.3 | +31.3 | +6.6 | +87.0 | 55.00% |
| fastMRI | joint high | 15/50 | -11.433 | 11.433 | -12.574 | -3.512 | +40.8 | +40.8 | +39.8 | +38.0 | 30.00% |
| fastMRI | efficient high | 15/50 | -11.433 | 11.433 | -12.574 | -3.512 | +40.8 | +40.8 | +39.8 | +38.0 | 30.00% |
| DL2SR | joint high | 23/50 | -11.867 | 11.867 | -29.791 | 0.129 | +28.6 | +28.6 | +4.8 | +78.3 | 46.00% |
| DL2SR | efficient high | 23/50 | -11.867 | 11.867 | -29.791 | 0.129 | +28.6 | +28.6 | +4.8 | +78.3 | 46.00% |
| BioSR | joint high | 22/50 | -2.434 | 2.434 | -62.902 | -0.013 | +40.4 | +40.4 | -2.0 | +53.8 | 44.00% |
| BioSR | efficient high | 22/50 | -2.434 | 2.434 | -62.902 | -0.013 | +40.4 | +40.4 | -2.0 | +53.8 | 44.00% |
| WorldStrat | joint high | 25/50 | -13.762 | 13.762 | -39.887 | -0.040 | +30.9 | +30.9 | +16.8 | +59.9 | 50.00% |
| WorldStrat | efficient high | 25/50 | -13.762 | 13.762 | -39.887 | -0.040 | +30.9 | +30.9 | +16.8 | +59.9 | 50.00% |

#### SSIM audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | joint high | 28/50 | 0.847871 | 0.152129 | 0.825968 | -0.084575 | +11.9 | +37.3 | +12.4 | +51.4 | 56.00% |
| CT-CvG | efficient high | 28/50 | 0.847871 | 0.152129 | 0.825968 | -0.084575 | +11.9 | +37.3 | +12.4 | +51.4 | 56.00% |
| CT-FBP | joint high | 18/50 | 0.434659 | 0.565341 | 0.628247 | 0.219858 | +32.5 | +15.9 | +21.1 | +101.5 | 36.00% |
| CT-FBP | efficient high | 18/50 | 0.434659 | 0.565341 | 0.628247 | 0.219858 | +32.5 | +15.9 | +21.1 | +101.5 | 36.00% |
| RD | joint high | 31/60 | 0.854235 | 0.145765 | 0.647760 | -0.095889 | +10.7 | +36.1 | +10.2 | +36.9 | 51.67% |
| RD | efficient high | 31/60 | 0.854235 | 0.145765 | 0.647760 | -0.095889 | +10.7 | +36.1 | +10.2 | +36.9 | 51.67% |
| OpenFWI | joint high | 7/20 | -0.052771 | 0.693061 | 0.409248 | -0.077501 | +46.6 | +29.5 | +8.6 | +36.7 | 35.00% |
| OpenFWI | efficient high | 7/20 | -0.075177 | 0.501173 | 0.367155 | -0.084118 | +23.9 | +49.0 | -2.6 | +31.2 | 35.00% |
| Sleipner | joint high | 13/20 | 0.931425 | 0.068575 | 0.539242 | -0.018633 | +12.7 | +60.6 | +11.0 | +64.9 | 65.00% |
| Sleipner | efficient high | 13/20 | 0.931425 | 0.068575 | 0.539242 | -0.018633 | +12.7 | +60.6 | +11.0 | +64.9 | 65.00% |
| fastMRI | joint high | 23/50 | 0.748548 | 0.251452 | 0.709141 | -0.268939 | +44.8 | +47.9 | +54.7 | +45.8 | 46.00% |
| fastMRI | efficient high | 23/50 | 0.748548 | 0.251452 | 0.709141 | -0.268939 | +44.8 | +47.9 | +54.7 | +45.8 | 46.00% |
| DL2SR | joint high | 26/50 | 0.841559 | 0.158441 | 0.530111 | -0.001629 | +18.0 | +44.8 | +12.6 | +97.2 | 52.00% |
| DL2SR | efficient high | 26/50 | 0.841559 | 0.158441 | 0.530111 | -0.001629 | +18.0 | +44.8 | +12.6 | +97.2 | 52.00% |
| BioSR | joint high | 26/50 | 0.895921 | 0.104079 | 0.204572 | -0.056776 | +13.6 | +50.8 | +16.1 | +41.8 | 52.00% |
| BioSR | efficient high | 26/50 | 0.895921 | 0.104079 | 0.204572 | -0.056776 | +13.6 | +50.8 | +16.1 | +41.8 | 52.00% |
| WorldStrat | joint high | 17/50 | 0.682171 | 0.317829 | 0.427078 | -0.065530 | +22.0 | +27.9 | +42.3 | +39.0 | 34.00% |
| WorldStrat | efficient high | 17/50 | 0.682171 | 0.317829 | 0.427078 | -0.065530 | +22.0 | +27.9 | +42.3 | +39.0 | 34.00% |

## Gemini-2.5-Flash-Image Completion Results

These tables use the same metric definitions as the GPT-image-2 audit, but on the completed Gemini run (`n = 50` for CT / paired cases and `n = 20` for OpenFWI / Sleipner). RD was not run in this Gemini round and is reported as `-`.
The reproducible evidence pack is `evidence_packs/gemini_25_flash_smoke5_metrics_v1/`.

### Principal metrics

| case | n | Consistency | Target Gap | Faithfulness | Improvement |
|---|---:|---:|---:|---:|---:|
| CT-CvG | 50 | 0.663 | -0.283 | 0.480 | -0.122 |
| CT-FBP | 50 | 0.300 | 0.107 | 0.280 | 0.334 |
| RD | - | - | - | - | - |
| OpenFWI | 20 | -0.099 | -0.122 | 0.350 | -0.895 |
| Sleipner | 20 | 0.314 | -0.317 | 0.400 | 0.043 |
| fastMRI | 50 | 0.522 | -0.494 | 0.480 | -0.250 |
| DL2SR | 50 | 0.654 | -0.130 | 0.500 | 0.011 |
| BioSR | 50 | 0.779 | 0.077 | 0.060 | 0.463 |
| WorldStrat | 50 | 0.574 | -0.072 | 0.340 | 0.123 |

### Improvement distribution

| case | n | mean | min | q1 | median | q3 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | 50 | -0.122 | -0.283 | -0.174 | -0.114 | -0.090 | 0.271 |
| CT-FBP | 50 | 0.334 | 0.022 | 0.181 | 0.339 | 0.498 | 0.649 |
| RD | - | - | - | - | - | - | - |
| OpenFWI | 20 | -0.895 | -2.679 | -1.487 | -0.549 | -0.163 | 0.026 |
| Sleipner | 20 | 0.043 | 0.000 | 0.000 | 0.019 | 0.062 | 0.237 |
| fastMRI | 50 | -0.250 | -0.557 | -0.373 | -0.232 | -0.139 | -0.024 |
| DL2SR | 50 | 0.011 | -0.431 | -0.143 | 0.014 | 0.130 | 0.543 |
| BioSR | 50 | 0.463 | -0.335 | 0.122 | 0.525 | 0.890 | 0.942 |
| WorldStrat | 50 | 0.123 | -0.108 | 0.037 | 0.111 | 0.197 | 0.493 |

### Regime atlas summary

OpenFWI remains excluded from the same-space regime atlas because its `Improvement` is a velocity-prior inversion-gain score. RD was not run.

| case | n | Faithfulness | median Improvement | Tail Rescue Margin | Aligned Gain Rate | Condition-only Gain Rate | Target-led Rescue Rate | Stable Mismatch Rate |
|---|---|---|---|---|---|---|---|---|
| CT-CvG | 50 | 0.480 | -0.114 | 0.047 | 0.000 | 0.060 | 0.000 | 0.940 |
| CT-FBP | 50 | 0.280 | 0.339 | 0.199 | 0.940 | 0.060 | 0.000 | 0.000 |
| RD | - | - | - | - | - | - | - | - |
| OpenFWI | 20 | - | - | - | - | - | - | - |
| Sleipner | 20 | 0.400 | 0.019 | 0.103 | 0.000 | 0.800 | 0.000 | 0.200 |
| fastMRI | 50 | 0.480 | -0.232 | 0.179 | 0.000 | 0.000 | 0.000 | 1.000 |
| DL2SR | 50 | 0.500 | 0.014 | 0.309 | 0.040 | 0.520 | 0.000 | 0.440 |
| BioSR | 50 | 0.060 | 0.525 | 0.404 | 0.720 | 0.100 | 0.060 | 0.120 |
| WorldStrat | 50 | 0.340 | 0.111 | 0.143 | 0.140 | 0.700 | 0.000 | 0.160 |

### Joint high / efficient high subsets

For each case, the following tables report the mean `binding`, `cost`, `fidelity`, and `gap` values over the samples that satisfy the subset definition.

#### RMSE audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | joint high | 26/50 | -15.373208 | 15.373208 | -16.845729 | -2.338476 | 35.94% | 35.94% | 33.25% | 39.85% | 52.00% |
| CT-CvG | efficient high | 26/50 | -15.373208 | 15.373208 | -16.845729 | -2.338476 | 35.94% | 35.94% | 33.25% | 39.85% | 52.00% |
| CT-FBP | joint high | 27/50 | -20.700232 | 20.700232 | -18.443539 | -0.171110 | 15.94% | 15.94% | 17.36% | 56.79% | 54.00% |
| CT-FBP | efficient high | 27/50 | -20.700232 | 20.700232 | -18.443539 | -0.171110 | 15.94% | 15.94% | 17.36% | 56.79% | 54.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 6/20 | -0.040 | 0.911 | -613.286 | -0.319 | +59.1 | +7.4 | +25.3 | +64.3 | 30.00% |
| OpenFWI | efficient high | 5/20 | -0.066 | 0.598 | -633.329 | -0.188 | +32.7 | +39.2 | +22.8 | +79.0 | 25.00% |
| Sleipner | joint high | 11/20 | -0.037 | 0.037 | -0.092 | -0.011 | +31.3 | +31.3 | +6.6 | +87.0 | 55.00% |
| Sleipner | efficient high | 11/20 | -0.037 | 0.037 | -0.092 | -0.011 | +31.3 | +31.3 | +6.6 | +87.0 | 55.00% |
| fastMRI | joint high | 24/50 | -11.433 | 11.433 | -12.574 | -3.512 | +40.8 | +40.8 | +39.8 | +38.0 | 48.00% |
| fastMRI | efficient high | 24/50 | -11.433 | 11.433 | -12.574 | -3.512 | +40.8 | +40.8 | +39.8 | +38.0 | 48.00% |
| DL2SR | joint high | 23/50 | -11.867 | 11.867 | -29.791 | -0.001629 | +28.6 | +28.6 | +4.8 | +78.3 | 46.00% |
| DL2SR | efficient high | 23/50 | -11.867 | 11.867 | -29.791 | -0.001629 | +28.6 | +28.6 | +4.8 | +78.3 | 46.00% |
| BioSR | joint high | 22/50 | -2.434 | 2.434 | -62.902 | -0.013 | +40.4 | +40.4 | -2.0 | +53.8 | 44.00% |
| BioSR | efficient high | 22/50 | -2.434 | 2.434 | -62.902 | -0.013 | +40.4 | +40.4 | -2.0 | +53.8 | 44.00% |
| WorldStrat | joint high | 25/50 | -13.762 | 13.762 | -39.887 | -0.040 | +30.9 | +30.9 | +16.8 | +59.9 | 50.00% |
| WorldStrat | efficient high | 25/50 | -13.762 | 13.762 | -39.887 | -0.040 | +30.9 | +30.9 | +16.8 | +59.9 | 50.00% |

#### SSIM audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | joint high | 24/50 | 0.768886 | 0.231114 | 0.718894 | -0.189181 | 16.02% | 31.47% | 14.93% | 33.27% | 48.00% |
| CT-CvG | efficient high | 24/50 | 0.768886 | 0.231114 | 0.718894 | -0.189181 | 16.02% | 31.47% | 14.93% | 33.27% | 48.00% |
| CT-FBP | joint high | 14/50 | 0.382525 | 0.617475 | 0.570371 | 0.180747 | 27.41% | 11.76% | 10.37% | 69.05% | 28.00% |
| CT-FBP | efficient high | 14/50 | 0.382525 | 0.617475 | 0.570371 | 0.180747 | 27.41% | 11.76% | 10.37% | 69.05% | 28.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 6/20 | -0.052771 | 0.693061 | 0.409248 | -0.077501 | +46.6 | +29.5 | +8.6 | +36.7 | 35.00% |
| OpenFWI | efficient high | 7/20 | -0.075177 | 0.501173 | 0.367155 | -0.084118 | +23.9 | +49.0 | -2.6 | +31.2 | 35.00% |
| Sleipner | joint high | 13/20 | 0.931425 | 0.068575 | 0.539242 | -0.018633 | +12.7 | +60.6 | +11.0 | +64.9 | 65.00% |
| Sleipner | efficient high | 13/20 | 0.931425 | 0.068575 | 0.539242 | -0.018633 | +12.7 | +60.6 | +11.0 | +64.9 | 65.00% |
| fastMRI | joint high | 23/50 | 0.748548 | 0.251452 | 0.709141 | -0.268939 | +44.8 | +47.9 | +54.7 | +45.8 | 46.00% |
| fastMRI | efficient high | 23/50 | 0.748548 | 0.251452 | 0.709141 | -0.268939 | +44.8 | +47.9 | +54.7 | +45.8 | 46.00% |
| DL2SR | joint high | 25/50 | 0.841559 | 0.158441 | 0.530111 | -0.001629 | +18.0 | +44.8 | +12.6 | +97.2 | 52.00% |
| DL2SR | efficient high | 25/50 | 0.841559 | 0.158441 | 0.530111 | -0.001629 | +18.0 | +44.8 | +12.6 | +97.2 | 52.00% |
| BioSR | joint high | 26/50 | 0.895921 | 0.104079 | 0.204572 | -0.056776 | +13.6 | +50.8 | +16.1 | +41.8 | 52.00% |
| BioSR | efficient high | 26/50 | 0.895921 | 0.104079 | 0.204572 | -0.056776 | +13.6 | +50.8 | +16.1 | +41.8 | 52.00% |
| WorldStrat | joint high | 17/50 | 0.682171 | 0.317829 | 0.427078 | -0.065530 | +22.0 | +27.9 | +42.3 | +39.0 | 34.00% |
| WorldStrat | efficient high | 17/50 | 0.682171 | 0.317829 | 0.427078 | -0.065530 | +22.0 | +27.9 | +42.3 | +39.0 | 34.00% |

#### SSIM audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT-CvG | joint high | 4/5 | 0.717959 | 0.282041 | 0.670434 | -0.240618 | 8.83% | 17.12% | 8.88% | 18.02% | 80.00% |
| CT-CvG | efficient high | 4/5 | 0.717959 | 0.282041 | 0.670434 | -0.240618 | 8.83% | 17.12% | 8.88% | 18.02% | 80.00% |
| CT-FBP | joint high | 3/5 | 0.414925 | 0.585075 | 0.517655 | 0.103611 | 19.56% | 10.40% | 7.67% | 58.81% | 60.00% |
| CT-FBP | efficient high | 3/5 | 0.414925 | 0.585075 | 0.517655 | 0.103611 | 19.56% | 10.40% | 7.67% | 58.81% | 60.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 2/5 | -0.071705 | 0.723930 | 0.256054 | -0.251719 | 28.60% | 71.46% | 68.12% | 21.59% | 40.00% |
| OpenFWI | efficient high | 2/5 | -0.071705 | 0.723930 | 0.256054 | -0.251719 | 28.60% | 71.46% | 68.12% | 21.59% | 40.00% |
| Sleipner | joint high | 2/5 | 0.869585 | 0.130415 | 0.581050 | -0.044121 | 116.56% | 78.21% | 100.12% | 89.37% | 40.00% |
| Sleipner | efficient high | 2/5 | 0.869585 | 0.130415 | 0.581050 | -0.044121 | 116.56% | 78.21% | 100.12% | 89.37% | 40.00% |
| fastMRI | joint high | 3/5 | 0.700999 | 0.299001 | 0.633272 | -0.336410 | 50.03% | 43.88% | 53.68% | 36.88% | 60.00% |
| fastMRI | efficient high | 3/5 | 0.700999 | 0.299001 | 0.633272 | -0.336410 | 50.03% | 43.88% | 53.68% | 36.88% | 60.00% |
| DL2SR | joint high | 4/5 | 0.758248 | 0.241752 | 0.487213 | -0.079476 | 13.00% | 26.52% | 10.99% | 39.34% | 80.00% |
| DL2SR | efficient high | 4/5 | 0.758248 | 0.241752 | 0.487213 | -0.079476 | 13.00% | 26.52% | 10.99% | 39.34% | 80.00% |
| BioSR | joint high | 0/5 | - | - | - | - | - | - | - | - | 0.00% |
| BioSR | efficient high | 0/5 | - | - | - | - | - | - | - | - | 0.00% |
| WorldStrat | joint high | 2/5 | 0.809822 | 0.190178 | 0.634374 | 0.027271 | 21.14% | 42.63% | 22.01% | 157.10% | 40.00% |
| WorldStrat | efficient high | 2/5 | 0.809822 | 0.190178 | 0.634374 | 0.027271 | 21.14% | 42.63% | 22.01% | 157.10% | 40.00% |

## Seedream-5.0 Completion Results

These tables use the same metric definitions as the GPT-image-2 audit, but on the completed Seedream run (`n = 50` for CT / paired cases and `n = 20` for OpenFWI / Sleipner). RD was not run in this Seedream round and is reported as `-`.

### Principal Metrics

| case | n | Consistency | Target Gap | Faithfulness | Improvement |
|---|---|---|---|---|---|
| CT-CvG | 50 | 0.791 | -0.141 | 0.480 | 0.258 |
| CT-FBP | 50 | 0.511 | -0.037 | 0.360 | 0.242 |
| RD | - | - | - | - | - |
| OpenFWI | 20 | -0.094 | -0.150 | 0.400 | -0.890 |
| Sleipner | 20 | 0.852 | -0.099 | 0.400 | -0.335 |
| fastMRI | 50 | 0.762 | -0.269 | 0.540 | -0.239 |
| DL2SR | 50 | 0.699 | -0.050 | 0.460 | 0.072 |
| BioSR | 50 | 0.534 | 0.097 | 0.200 | 0.451 |
| WorldStrat | 50 | 0.379 | -0.238 | 0.240 | -0.095 |

### Improvement Distribution

| case | n | mean | min | q1 | median | q3 | max |
|---|---|---|---|---|---|---|---|
| CT-CvG | 50 | 0.258 | -0.105 | 0.144 | 0.300 | 0.360 | 0.509 |
| CT-FBP | 50 | 0.242 | -0.372 | 0.023 | 0.317 | 0.451 | 0.660 |
| RD | - | - | - | - | - | - | - |
| OpenFWI | 20 | -0.890 | -1.194 | -1.031 | -1.020 | -0.626 | -0.581 |
| Sleipner | 20 | -0.335 | -0.458 | -0.403 | -0.343 | -0.308 | -0.074 |
| fastMRI | 50 | -0.239 | -0.578 | -0.407 | -0.199 | -0.046 | 0.031 |
| DL2SR | 50 | 0.072 | -0.332 | -0.049 | 0.062 | 0.216 | 0.508 |
| BioSR | 50 | 0.451 | 0.078 | 0.330 | 0.427 | 0.595 | 0.812 |
| WorldStrat | 50 | -0.095 | -0.343 | -0.168 | -0.126 | -0.003 | 0.234 |

### Regime Atlas Summary

OpenFWI remains excluded from the same-space regime atlas because its `Improvement` is a velocity-prior inversion-gain score. RD was not run.

| case | n | Faithfulness | median Improvement | Tail Rescue Margin | Aligned Gain Rate | Condition-only Gain Rate | Target-led Rescue Rate | Stable Mismatch Rate |
|---|---|---|---|---|---|---|---|---|
| CT-CvG | 50 | 0.480 | 0.300 | 0.100 | 0.000 | 0.920 | 0.000 | 0.080 |
| CT-FBP | 50 | 0.360 | 0.317 | 0.226 | 0.440 | 0.340 | 0.000 | 0.220 |
| RD | - | - | - | - | - | - | - | - |
| OpenFWI | 20 | - | - | - | - | - | - | - |
| Sleipner | 20 | 0.400 | -0.343 | 0.072 | 0.000 | 0.000 | 0.000 | 1.000 |
| fastMRI | 50 | 0.540 | -0.199 | 0.175 | 0.000 | 0.040 | 0.000 | 0.960 |
| DL2SR | 50 | 0.460 | 0.062 | 0.231 | 0.200 | 0.460 | 0.160 | 0.180 |
| BioSR | 50 | 0.200 | 0.427 | 0.347 | 0.960 | 0.040 | 0.000 | 0.000 |
| WorldStrat | 50 | 0.240 | -0.126 | 0.154 | 0.040 | 0.220 | 0.000 | 0.740 |

### Joint High / Efficient High Subsets

For each case, the following tables report the mean `binding`, `cost`, `fidelity`, and `gap` values over the samples that satisfy the subset definition.

#### RMSE Audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CT-CvG | joint high | 29/50 | -8.624907 | 8.624907 | -8.849356 | -0.730051 | 41.08% | 41.08% | 38.98% | 60.45% | 58.00% |
| CT-CvG | efficient high | 29/50 | -8.624907 | 8.624907 | -8.849356 | -0.730051 | 41.08% | 41.08% | 38.98% | 60.45% | 58.00% |
| CT-FBP | joint high | 31/50 | -17.094267 | 17.094267 | -18.169595 | -0.178436 | 41.13% | 41.13% | 41.03% | 79.86% | 62.00% |
| CT-FBP | efficient high | 31/50 | -17.094267 | 17.094267 | -18.169595 | -0.178436 | 41.13% | 41.13% | 41.03% | 79.86% | 62.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 1/5 | -0.086156 | 0.670155 | -795.337891 | -0.580981 | 8.37% | 41.62% | 23.56% | 34.75% | 20.00% |
| OpenFWI | efficient high | 1/5 | -0.086156 | 0.670155 | -795.337891 | -0.580981 | 8.37% | 41.62% | 23.56% | 34.75% | 20.00% |
| Sleipner | joint high | 9/20 | -10.556241 | 10.556241 | -26.049225 | -0.282370 | 33.12% | 33.12% | 19.40% | 30.37% | 45.00% |
| Sleipner | efficient high | 9/20 | -10.556241 | 10.556241 | -26.049225 | -0.282370 | 33.12% | 33.12% | 19.40% | 30.37% | 45.00% |
| fastMRI | joint high | 34/50 | -9.242800 | 9.242800 | -11.451232 | -2.361503 | 47.38% | 47.38% | 41.26% | 73.41% | 68.00% |
| fastMRI | efficient high | 34/50 | -9.242800 | 9.242800 | -11.451232 | -2.361503 | 47.38% | 47.38% | 41.26% | 73.41% | 68.00% |
| DL2SR | joint high | 25/50 | -11.710396 | 11.710396 | -34.263521 | -0.015176 | 36.02% | 36.02% | 7.52% | 83.86% | 50.00% |
| DL2SR | efficient high | 25/50 | -11.710396 | 11.710396 | -34.263521 | -0.015176 | 36.02% | 36.02% | 7.52% | 83.86% | 50.00% |
| BioSR | joint high | 7/50 | -24.339337 | 24.339337 | -36.465484 | 0.304241 | 21.57% | 21.57% | 21.22% | 30.77% | 14.00% |
| BioSR | efficient high | 7/50 | -24.339337 | 24.339337 | -36.465484 | 0.304241 | 21.57% | 21.57% | 21.22% | 30.77% | 14.00% |
| WorldStrat | joint high | 21/50 | -21.503484 | 21.503484 | -52.261509 | -0.167285 | 18.41% | 18.41% | 1.18% | 39.96% | 42.00% |
| WorldStrat | efficient high | 21/50 | -21.503484 | 21.503484 | -52.261509 | -0.167285 | 18.41% | 18.41% | 1.18% | 39.96% | 42.00% |

#### SSIM Audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CT-CvG | joint high | 2/5 | 0.789782 | 0.210218 | 0.790835 | -0.124279 | 10.58% | 26.44% | 10.18% | 35.09% | 40.00% |
| CT-CvG | efficient high | 2/5 | 0.789782 | 0.210218 | 0.790835 | -0.124279 | 10.58% | 26.44% | 10.18% | 35.09% | 40.00% |
| CT-FBP | joint high | 2/5 | 0.546330 | 0.453670 | 0.290148 | -0.128114 | 13.41% | 12.46% | 8.30% | 13.21% | 40.00% |
| CT-FBP | efficient high | 2/5 | 0.546330 | 0.453670 | 0.290148 | -0.128114 | 13.41% | 12.46% | 8.30% | 13.21% | 40.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 1/5 | -0.086156 | 0.670155 | 0.402099 | -0.103813 | 8.37% | 41.62% | 24.52% | 30.98% | 20.00% |
| OpenFWI | efficient high | 2/5 | -0.115652 | 0.739264 | 0.298264 | -0.084009 | -23.00% | 35.60% | -7.64% | 44.15% | 40.00% |
| Sleipner | joint high | 8/20 | 0.652728 | 0.347272 | 0.413299 | -0.103651 | 108.13% | 49.41% | 86.46% | 67.30% | 40.00% |
| Sleipner | efficient high | 8/20 | 0.652728 | 0.347272 | 0.413299 | -0.103651 | 108.13% | 49.41% | 86.46% | 67.30% | 40.00% |
| fastMRI | joint high | 24/50 | 0.712998 | 0.287002 | 0.664288 | -0.313180 | 36.47% | 39.90% | 44.12% | 36.55% | 48.00% |
| fastMRI | efficient high | 24/50 | 0.712998 | 0.287002 | 0.664288 | -0.313180 | 36.47% | 39.90% | 44.12% | 36.55% | 48.00% |
| DL2SR | joint high | 25/50 | 0.871991 | 0.128009 | 0.498076 | -0.039958 | 33.36% | 63.02% | 25.02% | 69.32% | 50.00% |
| DL2SR | efficient high | 25/50 | 0.871991 | 0.128009 | 0.498076 | -0.039958 | 33.36% | 63.02% | 25.02% | 69.32% | 50.00% |
| BioSR | joint high | 3/50 | 0.805782 | 0.194218 | 0.341664 | 0.101384 | 3.47% | 12.22% | -2.60% | 31.59% | 6.00% |
| BioSR | efficient high | 3/50 | 0.805782 | 0.194218 | 0.341664 | 0.101384 | 3.47% | 12.22% | -2.60% | 31.59% | 6.00% |
| WorldStrat | joint high | 17/50 | 0.764840 | 0.235160 | 0.389957 | -0.018287 | 33.17% | 44.75% | 16.10% | 74.48% | 34.00% |
| WorldStrat | efficient high | 17/50 | 0.764840 | 0.235160 | 0.389957 | -0.018287 | 33.17% | 44.75% | 16.10% | 74.48% | 34.00% |

## Qwen-2.0-2026-03-03 Completion Results

These tables use the same metric definitions as the GPT-image-2 audit, but on the completed Qwen run. RD was not run in this Qwen round and is reported as `-`.
The reproducible evidence pack is `evidence_packs/qwen_image_2_0_2026_03_03_completion_metrics_v1/`.

### Principal metrics

| case | n | Consistency | Target Gap | Faithfulness | Improvement |
|---|---|---|---|---|---|
| CT-CvG | 50 | 0.096 | -0.813 | 0.440 | -0.040 |
| CT-FBP | 50 | 0.086 | -0.322 | 0.380 | -0.052 |
| RD | - | - | - | - | - |
| OpenFWI | 20 | -0.766 | -0.364 | 0.350 | -1.792 |
| Sleipner | 20 | 0.057 | -0.482 | 0.300 | -0.001 |
| fastMRI | 50 | 0.094 | -0.875 | 0.300 | -0.046 |
| DL2SR | 50 | 0.090 | -0.478 | 0.260 | -0.242 |
| BioSR | 50 | 0.096 | -0.157 | 0.260 | 0.005 |
| WorldStrat | 50 | 0.154 | -0.312 | 0.280 | -0.011 |

### Improvement distribution

| case | n | mean | min | q1 | median | q3 | max |
|---|---|---|---|---|---|---|---|
| CT-CvG | 50 | -0.040 | -0.101 | -0.050 | -0.036 | -0.027 | -0.008 |
| CT-FBP | 50 | -0.052 | -0.162 | -0.108 | -0.028 | 0.000 | 0.010 |
| RD | - | - | - | - | - | - | - |
| OpenFWI | 20 | -1.792 | -4.858 | -2.346 | -1.349 | -0.719 | -0.092 |
| Sleipner | 20 | -0.001 | -0.021 | 0.000 | 0.000 | 0.000 | 0.001 |
| fastMRI | 50 | -0.046 | -0.259 | -0.054 | -0.033 | -0.018 | -0.011 |
| DL2SR | 50 | -0.242 | -0.465 | -0.302 | -0.251 | -0.178 | 0.000 |
| BioSR | 50 | 0.005 | 0.000 | 0.000 | 0.001 | 0.003 | 0.080 |
| WorldStrat | 50 | -0.011 | -0.309 | 0.000 | 0.000 | 0.003 | 0.122 |

### Regime atlas summary

OpenFWI remains excluded from the same-space regime atlas because its `Improvement` is a velocity-prior inversion-gain score. RD was not run.

| case | n | Faithfulness | median Improvement | Tail Rescue Margin | Aligned Gain Rate | Condition-only Gain Rate | Target-led Rescue Rate | Stable Mismatch Rate |
|---|---|---|---|---|---|---|---|---|
| CT-CvG | 50 | 0.440 | -0.036 | 0.020 | 0.000 | 0.000 | 0.000 | 1.000 |
| CT-FBP | 50 | 0.380 | -0.028 | 0.029 | 0.000 | 0.360 | 0.000 | 0.640 |
| RD | - | - | - | - | - | - | - | - |
| OpenFWI | 20 | - | - | - | - | - | - | - |
| Sleipner | 20 | 0.300 | 0.000 | 0.000 | 0.000 | 0.900 | 0.000 | 0.100 |
| fastMRI | 50 | 0.300 | -0.033 | 0.018 | 0.000 | 0.000 | 0.000 | 1.000 |
| DL2SR | 50 | 0.260 | -0.251 | 0.123 | 0.000 | 0.020 | 0.000 | 0.980 |
| BioSR | 50 | 0.260 | 0.001 | 0.008 | 0.060 | 0.720 | 0.020 | 0.200 |
| WorldStrat | 50 | 0.280 | 0.000 | 0.018 | 0.100 | 0.600 | 0.040 | 0.260 |

### Joint High / Efficient High Subsets

For each case, the following tables report the mean `binding`, `cost`, `fidelity`, and `gap` values over the samples that satisfy the subset definition.

#### RMSE Audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CT-CvG | joint high | 25/50 | -91.745975 | 91.745975 | -92.120562 | -16.775720 | 13.31% | 13.31% | 13.23% | 15.62% | 50.00% |
| CT-CvG | efficient high | 25/50 | -91.745975 | 91.745975 | -92.120562 | -16.775720 | 13.31% | 13.31% | 13.23% | 15.62% | 50.00% |
| CT-FBP | joint high | 23/50 | -91.157554 | 91.157554 | -92.161743 | -4.834098 | 15.56% | 15.56% | 16.05% | 17.75% | 46.00% |
| CT-FBP | efficient high | 23/50 | -91.157554 | 91.157554 | -92.161743 | -4.834098 | 15.56% | 15.56% | 16.05% | 17.75% | 46.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 4/20 | -0.723328 | 1.441407 | -1017.189163 | -0.849684 | 5.55% | 27.66% | 10.94% | 52.60% | 20.00% |
| OpenFWI | efficient high | 8/20 | -0.785224 | 1.024096 | -1092.613808 | -0.878140 | -2.54% | 48.60% | 4.34% | 51.01% | 40.00% |
| Sleipner | joint high | 6/20 | -71.190728 | 71.190728 | -71.520944 | -1.784986 | 10.78% | 10.78% | 10.23% | 35.23% | 30.00% |
| Sleipner | efficient high | 6/20 | -71.190728 | 71.190728 | -71.520944 | -1.784986 | 10.78% | 10.78% | 10.23% | 35.23% | 30.00% |
| fastMRI | joint high | 12/50 | -94.479507 | 94.479507 | -95.906576 | -16.487613 | 23.27% | 23.27% | 22.41% | 69.55% | 24.00% |
| fastMRI | efficient high | 12/50 | -94.479507 | 94.479507 | -95.906576 | -16.487613 | 23.27% | 23.27% | 22.41% | 69.55% | 24.00% |
| DL2SR | joint high | 21/50 | -93.423288 | 93.423288 | -106.336070 | -2.041681 | 17.73% | 17.73% | 15.81% | 26.78% | 42.00% |
| DL2SR | efficient high | 21/50 | -93.423288 | 93.423288 | -106.336070 | -2.041681 | 17.73% | 17.73% | 15.81% | 26.78% | 42.00% |
| BioSR | joint high | 18/50 | -126.256671 | 126.256671 | -101.125187 | -0.677163 | 12.40% | 12.40% | 15.67% | 37.11% | 36.00% |
| BioSR | efficient high | 18/50 | -126.256671 | 126.256671 | -101.125187 | -0.677163 | 12.40% | 12.40% | 15.67% | 37.11% | 36.00% |
| WorldStrat | joint high | 17/50 | -111.303177 | 111.303177 | -110.266353 | -1.431886 | 15.21% | 15.21% | 14.09% | 41.92% | 34.00% |
| WorldStrat | efficient high | 17/50 | -111.303177 | 111.303177 | -110.266353 | -1.431886 | 15.21% | 15.21% | 14.09% | 41.92% | 34.00% |

#### SSIM Audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CT-CvG | joint high | 22/50 | 0.117404 | 0.882596 | 0.119629 | -0.787791 | 22.91% | 2.42% | 24.40% | 3.08% | 44.00% |
| CT-CvG | efficient high | 22/50 | 0.117404 | 0.882596 | 0.119629 | -0.787791 | 22.91% | 2.42% | 24.40% | 3.08% | 44.00% |
| CT-FBP | joint high | 19/50 | 0.110651 | 0.889349 | 0.114241 | -0.297792 | 28.89% | 2.71% | 30.31% | 7.58% | 38.00% |
| CT-FBP | efficient high | 19/50 | 0.110651 | 0.889349 | 0.114241 | -0.297792 | 28.89% | 2.71% | 30.31% | 7.58% | 38.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 4/20 | -0.691387 | 1.038018 | 0.167594 | -0.238867 | 9.72% | 47.90% | 23.94% | 34.39% | 20.00% |
| OpenFWI | efficient high | 7/20 | -0.745455 | 0.896981 | 0.147202 | -0.284164 | 2.66% | 54.98% | 8.86% | 21.95% | 35.00% |
| Sleipner | joint high | 6/20 | 0.073176 | 0.926824 | 0.068595 | -0.377775 | 28.28% | 1.71% | 21.28% | 21.64% | 30.00% |
| Sleipner | efficient high | 6/20 | 0.073176 | 0.926824 | 0.068595 | -0.377775 | 28.28% | 1.71% | 21.28% | 21.64% | 30.00% |
| fastMRI | joint high | 15/50 | 0.136632 | 0.863368 | 0.119952 | -0.842828 | 44.90% | 4.67% | 50.17% | 3.63% | 30.00% |
| fastMRI | efficient high | 15/50 | 0.136632 | 0.863368 | 0.119952 | -0.842828 | 44.90% | 4.67% | 50.17% | 3.63% | 30.00% |
| DL2SR | joint high | 13/50 | 0.118937 | 0.881063 | 0.063237 | -0.431910 | 32.52% | 3.21% | 24.31% | 9.60% | 26.00% |
| DL2SR | efficient high | 13/50 | 0.118937 | 0.881063 | 0.063237 | -0.431910 | 32.52% | 3.21% | 24.31% | 9.60% | 26.00% |
| BioSR | joint high | 13/50 | 0.131780 | 0.868220 | 0.147081 | -0.067672 | 37.21% | 3.95% | 25.90% | 56.87% | 26.00% |
| BioSR | efficient high | 13/50 | 0.131780 | 0.868220 | 0.147081 | -0.067672 | 37.21% | 3.95% | 25.90% | 56.87% | 26.00% |
| WorldStrat | joint high | 14/50 | 0.193232 | 0.806768 | 0.084135 | -0.112933 | 25.84% | 4.69% | -11.66% | 63.84% | 28.00% |
| WorldStrat | efficient high | 14/50 | 0.193232 | 0.806768 | 0.084135 | -0.112933 | 25.84% | 4.69% | -11.66% | 63.84% | 28.00% |

## Grok-4.2-Image Completion Results

These tables use the same metric definitions as the GPT-image-2 audit, but on the completed Grok-4.2 image run (`n = 50` for CT / paired cases and `n = 20` for OpenFWI / Sleipner). RD was not run in this Grok round and is reported as `-`.
The reproducible evidence pack is `evidence_packs/grok_42_image_completion_metrics_v1/`.

### Principal metrics

| case | n | Consistency | Target Gap | Faithfulness | Improvement |
|---|---|---|---|---|---|
| CT-CvG | 50 | 0.789 | -0.179 | 0.740 | 0.123 |
| CT-FBP | 50 | 0.572 | -0.041 | 0.200 | 0.071 |
| RD | - | - | - | - | - |
| OpenFWI | 20 | -0.576 | -0.375 | 0.350 | -1.500 |
| Sleipner | 20 | 0.848 | -0.074 | 0.750 | 0.059 |
| fastMRI | 50 | 0.503 | -0.520 | 0.480 | -0.238 |
| DL2SR | 50 | 0.796 | -0.053 | 0.640 | 0.320 |
| BioSR | 50 | 0.722 | 0.015 | 0.460 | 0.593 |
| WorldStrat | 50 | 0.721 | -0.102 | 0.620 | -0.015 |

### Improvement distribution

| case | n | mean | min | q1 | median | q3 | max |
|---|---|---|---|---|---|---|---|
| CT-CvG | 50 | 0.123 | -0.199 | -0.066 | 0.124 | 0.327 | 0.504 |
| CT-FBP | 50 | 0.071 | -0.369 | -0.082 | 0.006 | 0.243 | 0.567 |
| RD | - | - | - | - | - | - | - |
| OpenFWI | 20 | -1.500 | -4.639 | -2.181 | -1.135 | -0.423 | -0.102 |
| Sleipner | 20 | 0.059 | -0.122 | 0.011 | 0.053 | 0.100 | 0.187 |
| fastMRI | 50 | -0.238 | -0.628 | -0.383 | -0.220 | -0.072 | -0.019 |
| DL2SR | 50 | 0.320 | -0.259 | 0.194 | 0.361 | 0.497 | 0.758 |
| BioSR | 50 | 0.593 | -0.694 | 0.126 | 0.850 | 0.912 | 0.958 |
| WorldStrat | 50 | -0.015 | -0.201 | -0.099 | -0.035 | 0.018 | 0.314 |

### Regime atlas summary

OpenFWI remains excluded from the same-space regime atlas because its `Improvement` is a velocity-prior inversion-gain score. RD was not run.

| case | n | Faithfulness | median Improvement | Tail Rescue Margin | Aligned Gain Rate | Condition-only Gain Rate | Target-led Rescue Rate | Stable Mismatch Rate |
|---|---|---|---|---|---|---|---|---|
| CT-CvG | 50 | 0.740 | 0.124 | 0.278 | 0.320 | 0.260 | 0.000 | 0.420 |
| CT-FBP | 50 | 0.200 | 0.006 | 0.482 | 0.300 | 0.280 | 0.000 | 0.420 |
| RD | - | - | - | - | - | - | - | - |
| OpenFWI | 20 | - | - | - | - | - | - | - |
| Sleipner | 20 | 0.750 | 0.053 | 0.106 | 0.050 | 0.800 | 0.000 | 0.150 |
| fastMRI | 50 | 0.480 | -0.220 | 0.186 | 0.000 | 0.000 | 0.000 | 1.000 |
| DL2SR | 50 | 0.640 | 0.361 | 0.263 | 0.440 | 0.440 | 0.020 | 0.100 |
| BioSR | 50 | 0.460 | 0.850 | 0.079 | 0.660 | 0.280 | 0.000 | 0.060 |
| WorldStrat | 50 | 0.620 | -0.035 | 0.194 | 0.080 | 0.280 | 0.020 | 0.620 |

### Joint High / Efficient High Subsets

For each case, the following tables report the mean `binding`, `cost`, `fidelity`, and `gap` values over the samples that satisfy the subset definition.

#### RMSE Audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CT-CvG | joint high | 38/50 | -3.915444 | 3.915444 | -6.142076 | -0.213309 | 81.34% | 81.34% | 73.05% | 93.82% | 76.00% |
| CT-CvG | efficient high | 38/50 | -3.915444 | 3.915444 | -6.142076 | -0.213309 | 81.34% | 81.34% | 73.05% | 93.82% | 76.00% |
| CT-FBP | joint high | 32/50 | -12.963154 | 12.963154 | -19.259016 | -0.207416 | 54.98% | 54.98% | 42.72% | 81.07% | 64.00% |
| CT-FBP | efficient high | 32/50 | -12.963154 | 12.963154 | -19.259016 | -0.207416 | 54.98% | 54.98% | 42.72% | 81.07% | 64.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 5/20 | -0.360733 | 0.971963 | -901.971674 | -0.468719 | 37.33% | 64.19% | 12.59% | 68.75% | 25.00% |
| OpenFWI | efficient high | 9/20 | -0.495458 | 1.409101 | -963.750851 | -0.636495 | 13.93% | 48.09% | 6.60% | 57.56% | 45.00% |
| Sleipner | joint high | 11/20 | -9.954948 | 9.954948 | -26.064900 | -0.125872 | 52.91% | 52.91% | 19.64% | 73.87% | 55.00% |
| Sleipner | efficient high | 11/20 | -9.954948 | 9.954948 | -26.064900 | -0.125872 | 52.91% | 52.91% | 19.64% | 73.87% | 55.00% |
| fastMRI | joint high | 27/50 | -10.876309 | 10.876309 | -12.727576 | -3.234744 | 69.54% | 69.54% | 65.85% | 74.23% | 54.00% |
| fastMRI | efficient high | 27/50 | -10.876309 | 10.876309 | -12.727576 | -3.234744 | 69.54% | 69.54% | 65.85% | 74.23% | 54.00% |
| DL2SR | joint high | 37/50 | -7.505415 | 7.505415 | -31.922678 | 0.058861 | 55.21% | 55.21% | 13.01% | 179.98% | 74.00% |
| DL2SR | efficient high | 37/50 | -7.505415 | 7.505415 | -31.922678 | 0.058861 | 55.21% | 55.21% | 13.01% | 179.98% | 74.00% |
| BioSR | joint high | 39/50 | -5.907831 | 5.907831 | -55.419977 | 0.086745 | 78.30% | 78.30% | 12.79% | 224.25% | 78.00% |
| BioSR | efficient high | 39/50 | -5.907831 | 5.907831 | -55.419977 | 0.086745 | 78.30% | 78.30% | 12.79% | 224.25% | 78.00% |
| WorldStrat | joint high | 42/50 | -9.393169 | 9.393169 | -45.916994 | -0.039896 | 57.44% | 57.44% | 13.59% | 86.50% | 84.00% |
| WorldStrat | efficient high | 42/50 | -9.393169 | 9.393169 | -45.916994 | -0.039896 | 57.44% | 57.44% | 13.59% | 86.50% | 84.00% |

#### SSIM Audit

| case | subset | n | binding | cost | fidelity | gap | binding +% | cost +% | fidelity +% | gap +% | subset rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CT-CvG | joint high | 37/50 | 0.971755 | 0.028245 | 0.897019 | -0.011242 | 23.16% | 86.61% | 22.83% | 93.71% | 74.00% |
| CT-CvG | efficient high | 37/50 | 0.971755 | 0.028245 | 0.897019 | -0.011242 | 23.16% | 86.61% | 22.83% | 93.71% | 74.00% |
| CT-FBP | joint high | 10/50 | 0.799227 | 0.200773 | 0.484802 | 0.062373 | 39.81% | 53.13% | 31.43% | 252.06% | 20.00% |
| CT-FBP | efficient high | 10/50 | 0.799227 | 0.200773 | 0.484802 | 0.062373 | 39.81% | 53.13% | 31.43% | 252.06% | 20.00% |
| RD | joint high | - | - | - | - | - | - | - | - | - | - |
| RD | efficient high | - | - | - | - | - | - | - | - | - | - |
| OpenFWI | joint high | 5/20 | -0.344737 | 0.800701 | 0.301168 | -0.158405 | 40.11% | 70.50% | 142.52% | 57.77% | 25.00% |
| OpenFWI | efficient high | 7/20 | -0.447685 | 1.036698 | 0.254481 | -0.198101 | 22.22% | 61.81% | 104.92% | 47.19% | 35.00% |
| Sleipner | joint high | 15/20 | 0.954550 | 0.045450 | 0.519405 | -0.017412 | 12.60% | 70.14% | 11.70% | 76.36% | 75.00% |
| Sleipner | efficient high | 15/20 | 0.954550 | 0.045450 | 0.519405 | -0.017412 | 12.60% | 70.14% | 11.70% | 76.36% | 75.00% |
| fastMRI | joint high | 24/50 | 0.737074 | 0.262926 | 0.666793 | -0.302958 | 46.61% | 47.12% | 53.45% | 41.73% | 48.00% |
| fastMRI | efficient high | 24/50 | 0.737074 | 0.262926 | 0.666793 | -0.302958 | 46.61% | 47.12% | 53.45% | 41.73% | 48.00% |
| DL2SR | joint high | 32/50 | 0.931527 | 0.068473 | 0.551316 | 0.019746 | 17.04% | 66.45% | 16.00% | 136.99% | 64.00% |
| DL2SR | efficient high | 32/50 | 0.931527 | 0.068473 | 0.551316 | 0.019746 | 17.04% | 66.45% | 16.00% | 136.99% | 64.00% |
| BioSR | joint high | 23/50 | 0.860209 | 0.139791 | 0.357836 | 0.077295 | 19.08% | 49.65% | 23.76% | 401.67% | 46.00% |
| BioSR | efficient high | 23/50 | 0.860209 | 0.139791 | 0.357836 | 0.077295 | 19.08% | 49.65% | 23.76% | 401.67% | 46.00% |
| WorldStrat | joint high | 31/50 | 0.838186 | 0.161814 | 0.336688 | -0.044054 | 16.25% | 42.00% | 10.28% | 56.90% | 62.00% |
| WorldStrat | efficient high | 31/50 | 0.838186 | 0.161814 | 0.336688 | -0.044054 | 16.25% | 42.00% | 10.28% | 56.90% | 62.00% |
