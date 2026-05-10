# V2 Multi-Model Evaluation Runbook

This runbook is for the V2 benchmark workflow in `Perturb-Engine`.

V2 uses:

- Dataset: `benchmark/data/test_suite_v2.json`
- Rejection audit: `benchmark/data/test_suite_v2_rejection_report.json`
- Builder: `benchmark/build_benchmark_dataset_v2.py`
- Inference: `benchmark/run_inference_v2.py`
- Metrics: `benchmark/calculate_metrics_v2.py`

V2 is separate from V1. Do not overwrite V1 files while running V2.

## What V2 Means

V1 selected 500 stratified MMLU questions first, then attempted perturbations. Some questions did not support a validated syntactic perturbation, so V1 had partial syntactic coverage.

V2 filters for tri-axis-valid questions. A question is accepted only if it has:

- one validated lexical perturbation
- one validated syntactic perturbation
- one validated pragmatic perturbation

This gives 100% perturbation coverage for all three axes, but it is a filtered dataset. Report it as:

```text
V1 = stratified benchmark with partial syntactic coverage
V2 = tri-axis-valid benchmark filtered for all perturbation availability
```

## 0. Required Files

Before running model inference, confirm these files exist:

```powershell
Test-Path benchmark\data\test_suite_v2.json
Test-Path benchmark\data\test_suite_v2_rejection_report.json
Test-Path benchmark\run_inference_v2.py
Test-Path benchmark\calculate_metrics_v2.py
```

Expected output for all commands:

```text
True
```

## 1. Verify V2 Dataset Integrity

Run:

```powershell
python -c "import json; d=json.load(open('benchmark/data/test_suite_v2.json',encoding='utf-8')); rows=d['test_suite']; print(len(rows)); print(d['statistics'])"
```

Expected:

```text
500
{'total_questions': 500, 'lexical_generated': 500, 'syntactic_generated': 500, 'pragmatic_generated': 500, 'all_three_axes': 500, 'coverage': {'lexical': '100.0%', 'syntactic': '100.0%', 'pragmatic': '100.0%'}}
```

Run:

```powershell
python -c "import json; d=json.load(open('benchmark/data/test_suite_v2.json',encoding='utf-8')); rows=d['test_suite']; print(sum(1 for r in rows if all(r['perturbations'].get(a) and r['perturbations'][a].get('validated') is True for a in ['lexical','syntactic','pragmatic'])))"
```

Expected:

```text
500
```

## 2. Environment Setup

Use Python 3.11 on the lab machine.

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install requirements:

```powershell
pip install -r benchmark\requirements.txt
python -m spacy download en_core_web_sm
```

Install CUDA PyTorch:

```powershell
pip uninstall torch -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify GPU:

```powershell
nvidia-smi
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Torch CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Expected:

```text
CUDA: True
GPU: NVIDIA RTX A5000
```

## 3. Hugging Face Access

Accept model terms before inference:

| Model ID | Hugging Face Page |
|---|---|
| `llama3-8b` | `https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct` |
| `mistral-7b` | `https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3` |
| `gemma-7b` | `https://huggingface.co/google/gemma-7b-it` |
| `phi3-mini` | `https://huggingface.co/microsoft/Phi-3-mini-4k-instruct` |

Login:

```powershell
hf auth login
```

Use a read-only Hugging Face token. If asked whether to add token as git credential, choose `N`.

## 4. Branch Naming

Use a V2-specific model branch:

```powershell
git checkout -b eval/major_project_28/v2/<model-id>
```

Examples:

```powershell
git checkout -b eval/major_project_28/v2/llama3-8b
git checkout -b eval/major_project_28/v2/mistral-7b
git checkout -b eval/major_project_28/v2/gemma-7b
git checkout -b eval/major_project_28/v2/phi3-mini
```

## 5. Run V2 Inference

Run only one assigned model. Do not run all models at once.

```powershell
python benchmark\run_inference_v2.py --model llama3-8b
python benchmark\run_inference_v2.py --model mistral-7b
python benchmark\run_inference_v2.py --model gemma-7b
python benchmark\run_inference_v2.py --model phi3-mini
```

Expected output file:

```text
benchmark/results/inference_results_v2_<model-id>.json
```

Examples:

```text
benchmark/results/inference_results_v2_llama3-8b.json
benchmark/results/inference_results_v2_mistral-7b.json
benchmark/results/inference_results_v2_gemma-7b.json
benchmark/results/inference_results_v2_phi3-mini.json
```

## 6. Compute V2 Metrics

Run the matching command:

```powershell
python benchmark\calculate_metrics_v2.py --model llama3-8b
python benchmark\calculate_metrics_v2.py --model mistral-7b
python benchmark\calculate_metrics_v2.py --model gemma-7b
python benchmark\calculate_metrics_v2.py --model phi3-mini
```

Expected outputs:

```text
benchmark/results/metrics_report_v2_<model-id>.json
benchmark/results/metrics_detailed_v2_<model-id>.csv
benchmark/results/metrics_summary_v2_<model-id>.csv
```

If more than one V2 model has metrics, this file is also created:

```text
benchmark/results/cross_model_comparison_v2.csv
```

## 7. Verify V2 Result Files

Use your model ID:

```powershell
Get-ChildItem benchmark\results\*v2_<model-id>*
```

For one completed model, expected files are:

```text
inference_results_v2_<model-id>.json
metrics_report_v2_<model-id>.json
metrics_detailed_v2_<model-id>.csv
metrics_summary_v2_<model-id>.csv
```

Check result question count:

```powershell
python -c "import json; d=json.load(open('benchmark/results/inference_results_v2_<model-id>.json',encoding='utf-8')); print(d['metadata']['num_questions']); print(d['metadata'].get('dataset_version'))"
```

Expected:

```text
500
v2
```

## 8. Add V2 Files To Git

Add only V2 files for your model:

```powershell
git add benchmark/results/inference_results_v2_<model-id>.json
git add benchmark/results/metrics_report_v2_<model-id>.json
git add benchmark/results/metrics_detailed_v2_<model-id>.csv
git add benchmark/results/metrics_summary_v2_<model-id>.csv
```

If `cross_model_comparison_v2.csv` changed and you are the person combining results:

```powershell
git add benchmark/results/cross_model_comparison_v2.csv
```

## 9. Commit And Push

Commit:

```powershell
git commit -m "Add v2 evaluation outputs for <model-id>"
```

Push:

```powershell
git push -u origin eval/major_project_28/v2/<model-id>
```

Open a pull request from the pushed branch.

## 10. Cleanup On Shared Lab System

Logout and remove credentials:

```powershell
hf auth logout
gh auth logout
Remove-Item -Recurse -Force "$HOME\.cache\huggingface" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "$HOME\.huggingface" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "$env:APPDATA\huggingface" -ErrorAction SilentlyContinue
Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
Remove-Item Env:HF_HOME -ErrorAction SilentlyContinue
Remove-Item Env:GITHUB_TOKEN -ErrorAction SilentlyContinue
Remove-Item Env:GH_TOKEN -ErrorAction SilentlyContinue
```

Verify logout:

```powershell
hf auth whoami
gh auth status
```

Both should report that you are not logged in.

## Important Rules

- Do not run `python benchmark\run_inference_v2.py --model all`.
- Do not use `benchmark/run_inference.py` for V2, because it writes V1-style filenames.
- Do not use `benchmark/calculate_metrics.py` for V2, because it reads V1-style filenames.
- Use V2 scripts only for V2 results.
- V2 results should be compared with V2 results, not directly mixed with V1 results.
- Keep `benchmark/data/test_suite_v2_rejection_report.json` with the dataset as the audit trail.
