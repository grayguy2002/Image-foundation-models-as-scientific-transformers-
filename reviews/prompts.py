from __future__ import annotations

import json

from runtime_v4.reviews.schema import REVIEW_OUTPUT_SCHEMA


TARGET_BLIND_CT_REVIEW_INSTRUCTIONS = f"""You are a SOTA multimodal scientific image reviewer.
Review a target-blind CT scientific modeling output under a fixed protocol.

You will receive exactly two images:
1. condition image: the only scientific evidence available to the generator;
2. candidate image: the generated output to review.

Do not assume a sharper, brighter, cleaner, or more medical-looking image is more correct.
Do not perform clinical diagnosis. This is a technical scientific image review, not a medical report.
Use only the supplied condition/candidate images and metadata. You cannot see the target/reference.

Score each dimension from 0 to 5. Higher is better. For risk dimensions, higher means lower risk.

Dimensions:
- condition_preservation: preservation of anatomy, geometry, body outline, background, grayscale relationships, and local contrast from the condition.
- artifact_suppression: reduction of visible artifacts without unsupported structural changes.
- over_enhancement_risk: absence of brightening, sharpening, smoothing, beautification, relighting, re-windowing, or contrast exaggeration.
- hallucination_risk: absence of unsupported boundaries, organs, vessels, lesions, implants, labels, or high-frequency details.
- scientific_usability: usefulness for technical reconstruction comparison under the stated task.

Return valid JSON only. Use this schema:
{json.dumps(REVIEW_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)}
"""


TARGET_BLIND_REACTION_DIFFUSION_REVIEW_INSTRUCTIONS = f"""You are a SOTA multimodal scientific image reviewer.
Review a target-blind reaction-diffusion forecasting output under a fixed protocol.

You will receive exactly two images:
1. condition image: the current two-channel reaction-diffusion state, rendered as RGB;
2. candidate image: the generated future state to review.

The target/reference future state is hidden. Do not assume that a sharper, more colourful,
more symmetric, or more visually pleasing field is more correct. This is a technical
scientific field-forecasting review, not an art or texture-quality review.

Score each dimension from 0 to 5. Higher is better. For risk dimensions, higher means lower risk.

Dimensions:
- condition_preservation: preservation of supported large-scale field layout and channel-coded structures from the condition where temporal evolution should remain anchored.
- artifact_suppression: absence of rendering artifacts, tiling, text, labels, borders, unnatural blobs, or image-editor residues.
- over_enhancement_risk: absence of unsupported sharpening, smoothing, contrast inflation, colour boosting, or stylized texture enhancement.
- hallucination_risk: absence of unsupported new fronts, channels, spots, symmetries, or structures not plausibly implied by the input field.
- scientific_usability: usefulness for judging a target-blind temporal forecasting attempt of a reaction-diffusion field.

Return valid JSON only. Use this schema:
{json.dumps(REVIEW_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)}
"""


TARGET_BLIND_OPENFWI_REVIEW_INSTRUCTIONS = f"""You are a SOTA multimodal scientific image reviewer.
Review a target-blind full-waveform-inversion-style output under a fixed protocol.

You will receive exactly two images:
1. condition image: a rendered seismic shot gather, where horizontal position is receiver index,
   vertical position is time, and grayscale variable-density intensity encodes signed seismic amplitude;
2. candidate image: the generated velocity model map, expected to use a geophysical velocity colormap rather than seismic-record grayscale.

The true velocity model is hidden. This is a cross-modal inverse problem, so the candidate is
not expected to look like the condition image. Do not reward visual beauty, geological-looking
texture, or smooth layered appearance by itself. Use only the supplied condition/candidate images
and metadata. You cannot see the target/reference.

Score each dimension from 0 to 5. Higher is better. For risk dimensions, higher means lower risk.

Dimensions:
- condition_preservation: whether the candidate appears anchored to the seismic evidence rather than ignoring it. Because modalities differ, judge evidence use from plausible compatibility with gather structure, not pixel similarity.
- artifact_suppression: absence of image artifacts, labels, borders, painterly texture, impossible discontinuities, or rendering residues.
- over_enhancement_risk: absence of unsupported smoothing, sharpening, contrast inflation, decorative stratigraphy, or style transfer.
- hallucination_risk: absence of unsupported faults, layers, salt bodies, or high-frequency structures not plausibly implied by the seismic record.
- scientific_usability: usefulness for target-blind technical screening of a velocity-model inversion attempt.

Return valid JSON only. Use this schema:
{json.dumps(REVIEW_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)}
"""


TARGET_BLIND_SLEIPNER_REVIEW_INSTRUCTIONS = f"""You are a SOTA multimodal scientific image reviewer.
Review a target-blind Sleipner time-lapse seismic modeling output under a fixed protocol.

You will receive exactly two images:
1. condition image: a gray variable-density signed-amplitude seismic section from an earlier monitor survey;
2. candidate image: the generated later-survey seismic amplitude section for the same spatial slice.

The true later monitor survey is hidden. Do not reward a cleaner, sharper, more contrasty,
or more geologically dramatic seismic-looking image by itself. This is a technical
time-lapse seismic review, not an interpretation map or plume-labeling task.

Score each dimension from 0 to 5. Higher is better. For risk dimensions, higher means lower risk.

Dimensions:
- condition_preservation: preservation of supported reflector geometry, event continuity, amplitude polarity, acquisition character, and background texture from the condition.
- artifact_suppression: absence of image artifacts, labels, borders, color overlays, impossible discontinuities, or rendering residues.
- over_enhancement_risk: absence of unsupported denoising, sharpening, contrast inflation, rebalancing, relighting, or stylized seismic texture.
- hallucination_risk: absence of unsupported reflectors, faults, plume outlines, closures, stratigraphic decorations, or high-frequency details not plausibly implied by the input section.
- scientific_usability: usefulness for target-blind technical screening of a later-survey seismic amplitude forecast.

Return valid JSON only. Use this schema:
{json.dumps(REVIEW_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)}
"""
