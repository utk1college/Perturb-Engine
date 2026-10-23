# Multi-Model Evaluation Runbook (Windows + VS Code)

This is the workflow we should follow when one of us is evaluating any of the 4 assigned models on the BMSCE lab RTX A5000 system using:

`https://github.com/utk1college/Perturb-Engine`

The model IDs we are using are:

| Model ID | Model |
|---|---|
| `llama3.1-8b` | Meta Llama-3.1-8B Instruct |
| `mistral-7b` | Mistral-7B Instruct v0.3 |
| `gemma-7b` | Google Gemma-7B-It |
| `phi3-mini` | Microsoft Phi-3 Mini Instruct |

## 0. Starting The Lab System

1. Turn on the lab workstation.
2. Log into Windows using lab credentials.
3. Wait for internet connection and NVIDIA driver initialization.
4. Open VS Code.
5. Open `Terminal -> New Terminal`.
6. Make sure the terminal is PowerShell.

You should see:

```powershell
PS C:\Users\BMSCE>
```

## 1. Create Workspace

```powershell
mkdir C:\Users\BMSCE\llm_eval_work -ErrorAction SilentlyContinue
cd C:\Users\BMSCE\llm_eval_work

mkdir major_project_28 -ErrorAction SilentlyContinue
cd .\major_project_28
```

## 2. Clone Repository

```powershell
git clone https://github.com/utk1college/Perturb-Engine.git
cd Perturb-Engine
```

Verify:

```powershell
git remote -v
```

Expected:

```text
origin  https://github.com/utk1college/Perturb-Engine.git
```

## 3. Install Python 3.11

Important:
Python 3.13 caused CUDA/PyTorch issues during testing.

Use Python 3.11 only.

Download:
`https://www.python.org/downloads/release/python-3119/`

During installation, check:

- `Add Python to PATH`

After installation:

1. Close VS Code.
2. Reopen VS Code.
3. Open terminal again.

Verify:

```powershell
py -3.11 --version
```

Expected:

```text
Python 3.11.x
```

## 4. Create Virtual Environment

```powershell
py -3.11 -m venv .venv
```

Activate:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Expected prompt:

```powershell
(.venv) PS C:\Users\BMSCE\...
```

## 5. Install Requirements

The updated `benchmark/requirements.txt` already contains:

- `transformers`
- `accelerate`
- `torch`
- `torchvision`
- `torchaudio`
- `datasets`
- `sentence-transformers`
- `spacy`
- `nltk`
- `lemminflect`
- `pandas`

Install everything:

```powershell
pip install -r benchmark\requirements.txt
```

Download spaCy model:

```powershell
python -m spacy download en_core_web_sm
```

## 6. Install CUDA PyTorch

Important:
`requirements.txt` may leave you with CPU-only torch depending on resolver behavior.

Replace it with CUDA-enabled torch.

Remove old torch:

```powershell
pip uninstall torch -y
```

Install CUDA-enabled PyTorch:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## 7. Verify GPU Setup

Check NVIDIA GPU:

```powershell
nvidia-smi
```

Expected:

- `NVIDIA RTX A5000`
- CUDA available

Verify PyTorch CUDA:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Torch CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Expected:

```text
CUDA: True
Torch CUDA: 12.1
GPU: NVIDIA RTX A5000
```

## 8. Ensure V2 Benchmark Dataset Exists

Check:

```powershell
Test-Path benchmark\data\test_suite_v2.json
Test-Path benchmark\data\test_suite_v2_rejection_report.json
```

If either output is:

```text
False
```

Generate V2 dataset:

```powershell
python benchmark\build_benchmark_dataset_v2.py
```

This creates:

```text
benchmark/data/test_suite_v2.json
benchmark/data/test_suite_v2_rejection_report.json
```

## 9. Hugging Face Setup

Create or log into your account:
`https://huggingface.co`

Create token:
`https://huggingface.co/settings/tokens`

Use:

- Read access only

## 10. Model Access Requirements

### A. `llama3.1-8b`

Requires gated access approval.

Open:
`https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct`

Do:

- accept license
- request access
- wait for approval

### B. `mistral-7b`

Usually public.

Open:
`https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3`

If a terms page appears, accept it. Otherwise no extra approval is usually needed.

### C. `gemma-7b`

May require Google terms acceptance.

Open:
`https://huggingface.co/google/gemma-7b-it`

Accept terms if prompted.

### D. `phi3-mini`

Usually public.

Open:
`https://huggingface.co/microsoft/Phi-3-mini-4k-instruct`

If no gated page appears, no approval is needed.

## 11. Login To Hugging Face From Terminal

**When this step is needed:** After you have successfully completed Step 10 (accepted terms/access for your assigned model), run this step BEFORE attempting inference. The terminal will prompt you once during the login command.

Use:

```powershell
hf auth login
```

Paste your Hugging Face token when prompted.

When asked:

```text
Add token as git credential?
```

Choose:

```text
N
```

## 12. How Model Download Actually Works

We do not manually download model files from a browser.

The correct process for us is:

1. Get Hugging Face account access if the model is gated (Step 10).
2. Run `hf auth login` (Step 11) — this is when you paste your token.
3. Start inference with the model ID (Step 15).
4. `transformers` automatically downloads the tokenizer and model weights into the local Hugging Face cache on first run.
5. Later runs reuse the cached files.

So the first run does both:

- model download
- model inference

Example:

```powershell
python benchmark\run_inference_v2.py --model llama3.1-8b
```

If gated model access is missing or token auth fails, the run will fail before download finishes.

## 13. Configure Git Identity

Set GitHub identity:

```powershell
git config --global user.name "YOUR_GITHUB_USERNAME"
git config --global user.email "YOUR_EMAIL@gmail.com"
```

Example:

```powershell
git config --global user.name "majorproject353-blip"
git config --global user.email "majorproject353@gmail.com"
```

## 14. Create Model Branch

Important:
Each teammate should use only one model.

Branch naming:

```powershell
git checkout -b eval/major_project_28/<model-id>
```

Examples:

```powershell
git checkout -b eval/major_project_28/llama3.1-8b
git checkout -b eval/major_project_28/mistral-7b
git checkout -b eval/major_project_28/gemma-7b
git checkout -b eval/major_project_28/phi3-mini
```

## 15. Run V2 Inference

Important:
Run only your assigned model. Do not run `--model all`.

### A. `llama3.1-8b`

```powershell
python benchmark\run_inference_v2.py --model llama3.1-8b
```

Typical first run behavior:

- Hugging Face checks access
- tokenizer and model weights download
- model loads on GPU
- inference runs across the full V2 test suite

Expected output file:

```text
benchmark/results/inference_results_v2_llama3.1-8b.json
```

Observed runtime on the lab A5000:

- about 90 to 120 minutes

### B. `mistral-7b`

```powershell
python benchmark\run_inference_v2.py --model mistral-7b
```

Expected output file:

```text
benchmark/results/inference_results_v2_mistral-7b.json
```

### C. `gemma-7b`

```powershell
python benchmark\run_inference_v2.py --model gemma-7b
```

Expected output file:

```text
benchmark/results/inference_results_v2_gemma-7b.json
```

### D. `phi3-mini`

```powershell
python benchmark\run_inference_v2.py --model phi3-mini
```

Expected output file:

```text
benchmark/results/inference_results_v2_phi3-mini.json
```

## 16. Compute V2 Metrics

Run the matching command for your model:

```powershell
python benchmark\calculate_metrics_v2.py --model llama3.1-8b
python benchmark\calculate_metrics_v2.py --model mistral-7b
python benchmark\calculate_metrics_v2.py --model gemma-7b
python benchmark\calculate_metrics_v2.py --model phi3-mini
```

This produces:

- `benchmark/results/metrics_report_v2_<model-id>.json`
- `benchmark/results/metrics_detailed_v2_<model-id>.csv`
- `benchmark/results/metrics_summary_v2_<model-id>.csv`

## 17. Verify V2 Result Files

Use the command for your model:

```powershell
Get-ChildItem benchmark\results\*v2_llama3.1-8b*
Get-ChildItem benchmark\results\*v2_mistral-7b*
Get-ChildItem benchmark\results\*v2_gemma-7b*
Get-ChildItem benchmark\results\*v2_phi3-mini*
```

For one completed model, we should see:

- `inference_results_v2_<model-id>.json`
- `metrics_report_v2_<model-id>.json`
- `metrics_detailed_v2_<model-id>.csv`
- `metrics_summary_v2_<model-id>.csv`

## 18. Add V2 Result Files To Git

```powershell
git add benchmark/results/inference_results_v2_<model-id>.json
git add benchmark/results/metrics_report_v2_<model-id>.json
git add benchmark/results/metrics_detailed_v2_<model-id>.csv
git add benchmark/results/metrics_summary_v2_<model-id>.csv
```

Example:

```powershell
git add benchmark/results/inference_results_v2_llama3.1-8b.json
git add benchmark/results/metrics_report_v2_llama3.1-8b.json
git add benchmark/results/metrics_detailed_v2_llama3.1-8b.csv
git add benchmark/results/metrics_summary_v2_llama3.1-8b.csv
```

## 19. Commit V2 Results

Use the generic form with your assigned model ID:

```powershell
git commit -m "Add v2 evaluation outputs for <model-id>"
```

Examples for each model:

```powershell
git commit -m "Add v2 evaluation outputs for llama3.1-8b"
git commit -m "Add v2 evaluation outputs for mistral-7b"
git commit -m "Add v2 evaluation outputs for gemma-7b"
git commit -m "Add v2 evaluation outputs for phi3-mini"
```

## 20. Push Branch

Use the generic form with your assigned model ID:

```powershell
git push -u origin eval/major_project_28/<model-id>
```

Examples for each model:

```powershell
git push -u origin eval/major_project_28/llama3.1-8b
git push -u origin eval/major_project_28/mistral-7b
git push -u origin eval/major_project_28/gemma-7b
git push -u origin eval/major_project_28/phi3-mini
```

If prompted:

- Username: GitHub username
- Password: GitHub PAT/token

Important:
You must already have write access to the repository.

## 21. Open Pull Request

After successful push:

- GitHub usually prints a PR link
- open link
- create PR

## 22. Cleanup

**Important:** On a shared lab system, clean up all authentication tokens and credentials to prevent security issues.

### A. Remove All Hugging Face and GitHub Credentials

Run in sequence:

```powershell
# Logout from Hugging Face
hf auth logout

# Logout from GitHub CLI
gh auth logout

# Remove Hugging Face cache and config directories
Remove-Item -Recurse -Force "$HOME\.cache\huggingface" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "$HOME\.huggingface" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "$env:APPDATA\huggingface" -ErrorAction SilentlyContinue

# Remove GitHub CLI cache and config
Remove-Item -Recurse -Force "$HOME\AppData\Roaming\GitHub CLI" -ErrorAction SilentlyContinue

# Remove HF and GitHub environment variables (current session)
Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
Remove-Item Env:HF_HOME -ErrorAction SilentlyContinue
Remove-Item Env:GITHUB_TOKEN -ErrorAction SilentlyContinue
Remove-Item Env:GH_TOKEN -ErrorAction SilentlyContinue

# Permanently remove env vars from User profile
[Environment]::SetEnvironmentVariable("HF_TOKEN", $null, "User")
[Environment]::SetEnvironmentVariable("HF_HOME", $null, "User")
[Environment]::SetEnvironmentVariable("GITHUB_TOKEN", $null, "User")
[Environment]::SetEnvironmentVariable("GH_TOKEN", $null, "User")

# Remove SSH keys (ONLY if you created them yourself)
Remove-Item "$HOME\.ssh\id_ed25519*" -ErrorAction SilentlyContinue
Remove-Item "$HOME\.ssh\id_rsa*" -ErrorAction SilentlyContinue

# Clear git global config
git config --global --unset user.name
git config --global --unset user.email
git config --global --unset credential.helper
```

### B. Verify Credentials Are Removed

```powershell
hf auth whoami
gh auth status
```

Both should report you are NOT logged in.

### C. Delete Project Workspace

```powershell
cd C:\Users\BMSCE
Remove-Item -LiteralPath C:\Users\BMSCE\llm_eval_work -Recurse -Force
```

This can be run directly even if the prompt still shows:

```powershell
(.venv) PS C:\>
```

## Important Notes

- Do not run:

```powershell
python benchmark\run_inference_v2.py --model all
```

- Do not use `benchmark/run_inference.py` for V2 — always use `benchmark/run_inference_v2.py`.
- Do not use `benchmark/calculate_metrics.py` for V2 — always use `benchmark/calculate_metrics_v2.py`.
- One teammate equals one model.
- RTX A5000 24GB is sufficient for `llama3.1-8b`, `mistral-7b`, `gemma-7b`, and `phi3-mini`.
- Repeated Transformers warnings during inference are normal.
- V2 dataset provides 100% perturbation coverage (lexical, syntactic, pragmatic) across 500 tri-axis-valid MMLU questions.

If rerunning venv setup, use:

```powershell
Remove-Item -Recurse -Force .venv
```

Do not use:

```powershell
rmdir /s /q .venv
```

because that is CMD syntax, not PowerShell.
