# Lab Evaluation Runbook (Windows + VS Code)

This runbook is for evaluating one assigned model on the shared lab machine using this repo:
`https://github.com/utk1college/Perturb-Engine`

Use it exactly in order.

## 1. Before You Start

- You are assigned exactly one model ID:
  - `llama3-8b`
  - `mistral-7b`
  - `gemma-7b`
  - `phi3-mini`
- Do not run `--model all` on shared machine.
- Keep your branch separate from teammates.

## 2. Open VS Code + Terminal

Open VS Code on lab system, then open **PowerShell** terminal.

If terminal opens at `PS C:\Users\BMSCE>`, continue with:

```powershell
mkdir C:\Users\BMSCE\llm_eval_work -ErrorAction SilentlyContinue
cd C:\Users\BMSCE\llm_eval_work
mkdir major_project_28 -ErrorAction SilentlyContinue
cd .\major_project_28
```

## 3. Clone the Repo

```powershell
git clone https://github.com/utk1college/Perturb-Engine.git
cd Perturb-Engine
```

Verify:

```powershell
git remote -v
```

## 4. Create and Activate Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 5. Install Requirements

```powershell
pip install -r benchmark\requirements.txt
pip install sentence-transformers spacy transformers nltk datasets lemminflect
python -m spacy download en_core_web_sm
```

Quick sanity check:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

## 5A. One-Model Quick Walkthrough (Recommended First Run)

Use this once to confirm full pipeline with one assigned model (example: `llama3-8b`).

1. Stay in repo root:
```powershell
cd C:\Users\BMSCE\llm_eval_work\major_project_28\Perturb-Engine
```

2. Ensure test suite exists:
```powershell
Test-Path benchmark\data\test_suite.json
```
- If `False`, create it:
```powershell
python benchmark\build_benchmark_dataset.py
```

3. (First time only) Ensure Hugging Face access for Llama 3:

- Log in / create account: `https://huggingface.co`
- Accept model access terms on:
  - `https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct`
- Create a token (Read access is enough):
  - `https://huggingface.co/settings/tokens`
- Login from terminal:
```powershell
huggingface-cli login
```
Paste token when prompted.

4. Run inference for one model (example):
```powershell
python benchmark\run_inference.py --model llama3-8b
```

On first run, model weights/tokenizer are downloaded automatically by `transformers` and cached locally.  
After download completes, inference starts.

5. Calculate metrics for the same model:
```powershell
python benchmark\calculate_metrics.py --model llama3-8b
```

6. Verify outputs:
```powershell
Get-ChildItem benchmark\results\*llama3-8b*
```

What you will get:
- `benchmark/results/inference_results_llama3-8b.json`
  - Contains per-question model responses for `original`, `lexical`, `syntactic`, `pragmatic`
  - Includes extracted answer letter (`A/B/C/D/INVALID`) and correctness per variant
- `benchmark/results/metrics_report_llama3-8b.json`
  - Full computed metrics: accuracy, flip rate, consistency, decay, PCS correlation, per-subject stats
- `benchmark/results/metrics_detailed_llama3-8b.csv`
  - Row-level table for each question (answers, correctness, PCS, similarity, flip flag)
- `benchmark/results/metrics_summary_llama3-8b.csv`
  - Compact summary table for reporting and cross-model comparison

Cloud note:
- For your current setup, use the lab RTX A5000 machine directly (best path).
- Cloud is optional only if lab access is unavailable; commands remain the same after cloning and setup.

## 6. Confirm GPU is Free Enough

```powershell
nvidia-smi
```

You have RTX A5000 24GB, so all four target models are feasible one-at-a-time.

## 7. Make Your Working Branch

Use branch naming so results stay traceable.

```powershell
git checkout -b eval/major_project_28/<model-id>
```

## 8. Ensure Benchmark Dataset Exists

Check:

```powershell
Test-Path benchmark\data\test_suite.json
```

- If `True`: continue.
- If `False`, generate once:

```powershell
python benchmark\build_benchmark_dataset.py
```

## 9. Run Inference for Your Assigned Model

Run only your model:

```powershell
python benchmark\run_inference.py --model <model-id>
```

Example:

```powershell
python benchmark\run_inference.py --model llama3-8b
```

Output file:
- `benchmark/results/inference_results_<model-id>.json`

Anti-overwrite rule:
- If your assigned model is `A`, you must run only model `A`.
- If teammate is assigned model `B`, they run only model `B`.
- Do not run the same model ID as another teammate on the same cycle.

## 10. Compute Metrics for Your Model

```powershell
python benchmark\calculate_metrics.py --model <model-id>
```

Expected outputs:
- `benchmark/results/metrics_report_<model-id>.json`
- `benchmark/results/metrics_detailed_<model-id>.csv`
- `benchmark/results/metrics_summary_<model-id>.csv`

## 11. Commit Only Your Model Outputs

```powershell
git status
git add benchmark/results/inference_results_<model-id>.json
git add benchmark/results/metrics_report_<model-id>.json
git add benchmark/results/metrics_detailed_<model-id>.csv
git add benchmark/results/metrics_summary_<model-id>.csv
git commit -m "Add evaluation outputs for <model-id>"
```

Double-check before push:
- Your `git status` should show only your model’s result files (and optional small doc notes).
- If you see another model’s result file, do not commit it.

## 12. Push with Temporary GitHub Token (PAT)

### Option A (recommended): interactive HTTPS push

```powershell
git push -u origin eval/major_project_28/<model-id>
```

When prompted:
- Username: your GitHub username
- Password: paste temporary PAT

Then open PR in browser from your branch.

### Option B: set remote URL with token (less safe, avoid unless needed)

Do not use unless interactive prompt is failing.

## 13. Remove Temporary Credentials After Push

Run all of these:

```powershell
git remote set-url origin https://github.com/utk1college/Perturb-Engine.git
cmdkey /list
```

If you see GitHub credential targets, delete them:

```powershell
cmdkey /delete:git:https://github.com
cmdkey /delete:LegacyGeneric:target=git:https://github.com
```

Also clear Git credential manager entry:

```powershell
@"
protocol=https
host=github.com
"@ | git credential-manager erase
```

## 14. Delete Local Workspace from Lab System

Move out of folder, then delete:

```powershell
cd C:\
Remove-Item -LiteralPath C:\llm_eval_work -Recurse -Force
```

If deletion fails because terminal is inside venv, close VS Code and retry.

## 15. What Is Ready in Current Repo vs What To Watch

Current repo is ready for the 4-model evaluation flow:
- model registry exists in `benchmark/config.py`
- inference script supports per-model run via `--model`
- metrics script supports per-model reports

Watch-outs:
- `benchmark/build_benchmark_dataset.py` has silent `except Exception: pass` blocks; if perturbation coverage looks lower than expected, inspect logs carefully.
- On shared machine, always run one model per teammate branch to avoid collisions.
