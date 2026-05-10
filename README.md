# Perturb-Engine

This repository is our benchmark pipeline for checking how reliably open-weight LLMs answer questions when we change the prompt form without intentionally changing the meaning.

Right now, we are using it to:

- generating validated perturbations of benchmark QA prompts
- running local Hugging Face model inference
- measuring correctness, consistency, flip rate, accuracy decay, and PCS-based robustness
- comparing multiple open-weight models under the same sampled dataset and same perturbations

We are not putting model-result analysis in this README. Those conclusions should stay in separate report files.

## Target Models

The four models we are evaluating are:

| Model ID | Model |
|---|---|
| `llama3.1-8b` | Meta Llama-3.1-8B Instruct |
| `mistral-7b` | Mistral-7B Instruct v0.3 |
| `gemma-7b` | Google Gemma-7B-It |
| `phi3-mini` | Microsoft Phi-3 Mini Instruct |

These model IDs are defined in `benchmark/config.py` and are used by the inference script:

```powershell
python benchmark\run_inference.py --model <model-id>
```

On the shared lab machine, we should not run `--model all`.

## Perturbation Engines

The core perturbation engines live in `src/`.

### Lexical Perturbation

File: `src/lexical_perturbation.py`

This module generates synonym-based substitutions while preserving grammatical role and approximate meaning.

Key ideas:

- WordNet synonym candidates
- spaCy POS filtering
- register and intensity heuristics
- SBERT semantic similarity validation
- bidirectional NLI validation

### Syntactic Perturbation

File: `src/syntactic_perturbation.py`

This module applies deterministic grammar-level transformations.

Key ideas:

- active/passive voice conversion
- compound sentence splitting
- subordinate/main clause reordering
- dependency parsing with spaCy
- morphology support through `lemminflect`
- SBERT semantic similarity validation
- bidirectional NLI validation

### Pragmatic Perturbation

File: `src/pragmatic_perturbation.py`

This module adds realistic prompt-level variation without changing the core question.

Key ideas:

- typo injection
- instruction reframing
- distractor/context suffixes
- SBERT semantic similarity validation
- asymmetric NLI validation for additive prompt changes

## Benchmark Folder

The `benchmark/` folder contains the full evaluation pipeline we are using for model evaluation.

| Path | Purpose |
|---|---|
| `benchmark/config.py` | Central config: dataset, subjects, sample size, model registry, prompt template, output paths |
| `benchmark/build_benchmark_dataset.py` | Builds the sampled benchmark dataset and generates perturbations |
| `benchmark/run_inference.py` | Loads one selected model and runs inference on original + perturbed prompts |
| `benchmark/calculate_metrics.py` | Computes accuracy, consistency, flip rate, accuracy decay, PCS correlation, and subject breakdown |
| `benchmark/data/test_suite.json` | Generated benchmark dataset used for inference |
| `benchmark/results/` | Model inference outputs and computed metric files |
| `benchmark/requirements.txt` | Dependencies and lab setup notes |

## Benchmark Data

The current benchmark dataset is generated from:

- Dataset: `cais/mmlu`
- Split: `test`
- Sampling strategy: stratified by subject
- Target size: 500 questions

The dataset build script:

```powershell
python benchmark\build_benchmark_dataset.py
```

This creates:

```text
benchmark/data/test_suite.json
```

Each entry contains:

- original question
- answer choices
- correct answer
- original formatted prompt
- lexical perturbation, if generated
- syntactic perturbation, if generated
- pragmatic perturbation, if generated
- PCS score and validation metadata for each generated perturbation

## Metrics

We compute metrics with:

```powershell
python benchmark\calculate_metrics.py --model <model-id>
```

The current metrics include:

- original accuracy
- perturbed accuracy per axis
- consistency rate
- correct-to-wrong flip rate
- absolute and relative accuracy decay
- PCS bucket accuracy
- per-subject breakdown
- SBERT similarity summary for accepted perturbations

Expected output files:

```text
benchmark/results/inference_results_<model-id>.json
benchmark/results/metrics_report_<model-id>.json
benchmark/results/metrics_detailed_<model-id>.csv
benchmark/results/metrics_summary_<model-id>.csv
```

## Evaluation Workflow

For environment setup, Hugging Face access, per-model execution, and cleanup on the lab machine, use:

`LAB_EVAL_RUNBOOK.md`

