# Image Foundation Models as Scientific Transformers

This repository contains the fixed-interface audit runtime for the manuscript
on frontier image foundation models as scientific transformers. It packages the
experiment specifications, prompt families, task adapters, metrics, report
builders and validation utilities used by the paper-facing audit.

## Canonical entry points

- `metrics/condition_target_metrics.md`: manuscript-facing metric note.
- `experiments/`: sealed experiment specifications.
- `prompt_families/`: versioned prompts used by the fixed image-only interface.
- `tasks/`: case adapters for CT, OpenFWI, paired reconstruction, reaction diffusion and Sleipner.
- `scripts/`: validation, run, audit, evidence-pack and report builders.
- `paper_figures/FIGURE_CONTRACT.md`: paper-facing figure contract.

## What is current

The current paper-level metrics are:

```text
Consistency
Target Gap
Faithfulness
Improvement
```

The current manuscript audit covers five image models:

```text
GPT-Image-2
Gemini-2.5-Flash
Qwen-2.0
Seedream 5.0
Grok-4.2
```

and eight scientific cases:

```text
CT-CvG
CT-FBP
OpenFWI
Sleipner
fastMRI
DL2SR
BioSR
WorldStrat
```

## Directory role

- `core/`: experiment loading, prompt resolution, sealed-run checks and runner orchestration.
- `backends/`: image-generation and review backend adapters plus backend JSON files.
- `experiments/`: sealed run specifications.
- `metrics/`: image and condition-target metric implementations.
- `prompt_families/`: versioned prompt interventions.
- `reviews/`: target-blind review packet and runner utilities.
- `scripts/`: report builders, validation scripts and experiment utilities.
- `tasks/`: dataset adapters and sample loaders.
- `tests/`: unit tests for framework and backend wrappers.

## Installation

From the project root:

```bash
python3 -m pip install -e .
```

Run the unit tests:

```bash
python3 -m unittest discover -s tests
```

Validate a sealed experiment spec:

```bash
python3 -m runtime_v4.scripts.validate_experiment_spec \
  --experiment-spec experiments/ct/ct_gpt_image2_cvg_copy_guard_smoke.json
```

Dry-run an experiment:

```bash
python3 -m runtime_v4.scripts.run_scientific_diagnostic \
  --experiment-spec experiments/ct/ct_gpt_image2_cvg_copy_guard_smoke.json \
  --dry-run
```

Provider-backed generation scripts require the relevant API-key environment
variables listed in `backends/*.json`; dry-run validation does not require
provider credentials.

## Data layout

Experiment specifications may reference local datasets through portable AGM
paths. For a fresh checkout, place the dataset bundle as a sibling directory
named `dataset/` next to this repository, or update the relevant experiment
specification paths before running provider-backed jobs.
