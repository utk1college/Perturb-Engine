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
| `llama3-8b` | Meta Llama-3-8B Instruct |
| `mistral-7b` | Mistral-7B Instruct v0.2 |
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

## Shared Lab Setup

For local model inference, we are using the BMSCE lab RTX A5000 system.

When VS Code opens a PowerShell terminal, the prompt should look like:

```powershell
PS C:\Users\BMSCE>
```

Create the workspace like this:

```powershell
mkdir C:\Users\BMSCE\llm_eval_work -ErrorAction SilentlyContinue
cd C:\Users\BMSCE\llm_eval_work

mkdir major_project_28 -ErrorAction SilentlyContinue
cd .\major_project_28
```

Clone the repository:

```powershell
git clone https://github.com/utk1college/Perturb-Engine.git
cd Perturb-Engine
```

Use Python 3.11, not Python 3.13:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install dependencies:

```powershell
pip install -r benchmark\requirements.txt
python -m spacy download en_core_web_sm
```

Install CUDA-enabled PyTorch:

```powershell
pip uninstall torch -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify the GPU:

```powershell
nvidia-smi
```

Verify PyTorch CUDA:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Torch CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Expected GPU:

```text
NVIDIA RTX A5000
```

For the full step-by-step lab workflow, use:

```text
LAB_EVAL_RUNBOOK.md
```

## Hugging Face Model Access

The model files are downloaded automatically by `transformers` during the first inference run. We should not manually download model files from a browser.

The flow we should follow is:

1. Create/login to a Hugging Face account.
2. Create a read token at `https://huggingface.co/settings/tokens`.
3. Accept gated model terms when required.
4. Run:

```powershell
hf auth login
```

5. Start inference:

```powershell
python benchmark\run_inference.py --model <model-id>
```

On the first run:

- Hugging Face checks access.
- Tokenizer/model weights are downloaded to the local HF cache.
- Model loads on GPU.
- Inference starts.

Model access pages:

| Model ID | Hugging Face Page | Access Notes |
|---|---|---|
| `llama3-8b` | `https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct` | Requires gated access approval |
| `mistral-7b` | `https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2` | Usually public; accept terms if prompted |
| `gemma-7b` | `https://huggingface.co/google/gemma-7b-it` | May require terms acceptance |
| `phi3-mini` | `https://huggingface.co/microsoft/Phi-3-mini-4k-instruct` | Usually public |

## Running One Assigned Model

Each teammate should run exactly one assigned model.

Create a branch:

```powershell
git checkout -b eval/major_project_28/<model-id>
```

Run inference:

```powershell
python benchmark\run_inference.py --model <model-id>
```

Compute metrics:

```powershell
python benchmark\calculate_metrics.py --model <model-id>
```

Verify result files:

```powershell
Get-ChildItem benchmark\results\*<model-id>*
```

Add result files:

```powershell
git add benchmark/results/inference_results_<model-id>.json
git add benchmark/results/metrics_report_<model-id>.json
git add benchmark/results/metrics_detailed_<model-id>.csv
git add benchmark/results/metrics_summary_<model-id>.csv
```

Commit:

```powershell
git commit -m "Add evaluation outputs for <model-id>"
```

Push:

```powershell
git push -u origin eval/major_project_28/<model-id>
```

## Cleanup On Lab Machine

After results are pushed and credentials are no longer needed:

```powershell
git remote set-url origin https://github.com/utk1college/Perturb-Engine.git
cmdkey /delete:git:https://github.com
cmdkey /delete:LegacyGeneric:target=git:https://github.com
```

Then remove the workspace:

```powershell
cd C:\
Remove-Item -LiteralPath C:\Users\BMSCE\llm_eval_work -Recurse -Force
```

This is valid even if the prompt still shows:

```powershell
(.venv) PS C:\>
```

