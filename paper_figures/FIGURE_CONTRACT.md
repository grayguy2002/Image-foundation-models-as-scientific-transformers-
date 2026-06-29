# Current Draft Visual Notes

These notes describe the current draft visuals only. They do not fix the final
paper figure order, figure count or panel composition. Existing draft figures can
be kept, merged, moved to supplementary material or deleted after the full
cross-case evidence structure is known.

The final manuscript should follow visual-argument stages, not preassigned
figure slots: define the missed evaluation setting, explain controlled variant
construction, show the main aggregate finding, decompose it into interpretable
axes, and then analyze failures or generality.

## Current Draft Visual: Diagnostic Framework

Core conclusion:
Text/image-conditioned foundation models for scientific modeling must be
evaluated as sealed evidence-processing systems, with separate readouts for
condition faithfulness, reference fidelity, prompt controllability, drift and
target-blind review.

Figure archetype:
Schematic-led composite.

Target journal/output:
Nature Machine Intelligence style draft figure; SVG primary, PDF/TIFF/PNG
secondary; editable text; Python/matplotlib only.

Final size:
Single-page width, approximately 183 mm by 105 mm.

Panel map:
- a: Controlled scientific modeling loop: condition image and task prompt enter
  a foundation model; candidate output is sealed before posthoc reference
  evaluation.
- b: Controlled variants: condition source crossed with prompt family and
  backend model, producing a matrix of sealed outputs.
- c: Diagnostic axes: condition faithfulness, reference fidelity, prompt
  controllability, enhancement/drift and target-blind review.

Evidence hierarchy:
- Hero evidence: the sealed loop separates generation from evaluation.
- Validation evidence: the controlled matrix explains how one backend can be
  probed by interventions rather than only ranked.
- Controls/robustness: target is posthoc only; LLM review is target-blind.

Reviewer risk:
- Risk: the framework may look like generic evaluation language.
- Mitigation: label each axis with observable measurements and connect it to
  whichever evidence package becomes central in the final manuscript.

## Current Draft Visual: CT Locked50 Motivating Pilot

Core conclusion:
In a controlled sparse-view CT pilot, a single metric hides a split between
condition preservation, reference fidelity, prompt-driven drift and target-blind
visual review; this split motivates the broader diagnostic framework.

Figure archetype:
Asymmetric mixed-modality figure.

Target journal/output:
Nature Machine Intelligence style motivating-results figure; SVG primary,
PDF/TIFF/PNG secondary; editable text; Python/matplotlib only.

Final size:
Single-page width, approximately 183 mm by 145 mm.

Panel map:
- a: Controlled 2 x 4 CT matrix: FBP or CvG condition crossed with copy guard,
  anti-enhancement, condition-faithful and open-modeling prompts.
- b: Condition drift versus target RMSE scatter, showing that the prompt family
  controls evidence drift and that target fidelity does not reduce to a single
  condition.
- c: Reference fidelity bars comparing condition RMSE and candidate RMSE for
  each cell.
- d: Prompt-family drift shifts, showing how guarded and open prompts occupy
  different condition-faithfulness regimes.
- e: Mismatch rate: SSIM can improve while RMSE worsens, especially under FBP
  open modeling.
- f: Target-blind LLM review axes separating condition preservation, artifact
  suppression, enhancement safety, hallucination safety and usability.
- g: Representative mismatch image plate from the sealed evidence pack.

Evidence hierarchy:
- Hero evidence: panel b, because it directly visualizes the fidelity split.
- Validation evidence: panels c and d quantify reference and prompt-control
  behavior.
- Controls/robustness: panels e and f show mismatch and target-blind review
  signals that are not identical to RMSE/SSIM.
- Representative image: panel g grounds the quantitative split in visual
  evidence.
- Manuscript role: introduce the framework need and motivate subsequent
  systematic experiments, not close the paper's main empirical claim. This
  visual can be deleted or moved to supplementary material if later cross-case
  evidence provides a stronger opening.

Statistics needed:
- n = 50 slices per condition/prompt cell; 400 generated outputs.
- Report means for aggregate bars and rates for mismatch counts.
- Scatter points are cell means rather than per-sample clouds to preserve
  readability in the main figure.

Source data needed:
- `aggregate_summary.csv`
- `sample_metrics_reviews.csv`
- `representative_cases/representative_panel.png`
- Generated source-data CSV files in the manuscript source-data directory.

Image-integrity notes:
- Image plate is copied from sealed posthoc representative cases.
- No target-visible prompts or target-derived descriptions are used in the
  target-blind generation/review evidence.
- Image display is for representative failure analysis; metric claims come from
  CSV source data.

Reviewer risk:
- Risk: CT is a single scientific domain.
- Mitigation: frame CT as a motivating pilot and first controlled instantiation
  of a modular diagnostic framework, not as the whole paper claim.
- Risk: LLM review could be mistaken for expert clinical diagnosis.
- Mitigation: describe it as target-blind technical image review, complementary
  to reference metrics.
- Risk: mismatch analysis could be read as saying SSIM or RMSE is invalid.
- Mitigation: state that mismatch shows the need for decomposed axes, not that
  any single metric is useless.
