# Lab runbook (owner): pre-fine-tuning evaluation

**Normal way:** put `perturb-eval-lab.zip` in Downloads, open Claude Code and paste the start prompt below. Claude unzips the bundle, does every step in this runbook, runs the job and reports to you. The steps below are only for running it by hand.

```
Unzip "$HOME\Downloads\perturb-eval-lab.zip" to E:\ (it creates E:\perturb-eval; overwrite nothing else), then open E:\perturb-eval\LAB_AGENT_PROMPT.md and follow it exactly from Setup onwards. I am the owner; message me at each checkpoint.
```

Lab machine: Windows PowerShell with an RTX A5000 (24 GB). It reuses the existing inference environment and HF cache from the earlier runs.

## 1. Unzip

The download link gives access to the dataset text, so **delete the filebin bin as soon as you have downloaded the zip.**

```powershell
Expand-Archive -Path "$HOME\Downloads\perturb-eval-lab.zip" -DestinationPath E:\ -Force
cd E:\perturb-eval
```

## 2. Use the existing environment

```powershell
$py = "E:\perturb-inference\.venv-inference\Scripts\python.exe"
$env:HF_HOME = "E:\hf-cache"
& $py -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
```

Expected: `2.8.0+cu126 4.57.1 True`. Qwen and Llama are already in `E:\hf-cache` at the pinned revisions.

## 3. Download the judge once (about 14.5 GB, Apache-2.0, no login needed)

```powershell
& $py -c "from huggingface_hub import snapshot_download; print(snapshot_download('prometheus-eval/prometheus-7b-v2.0', revision='66ffb1fc20beebfb60a3964a957d9011723116c5'))"
```

## 4. Check everything

```powershell
& $py src\env_check.py
```

Every line must say `OK`. Then set `$env:HF_HUB_OFFLINE = "1"` so nothing contacts the network during the run.

## 5. Keep the machine awake

Set the Windows power plan so it never sleeps while plugged in. The run takes several hours.

## 6. Hand over to Claude (Sonnet) on the lab machine

Open Claude Code in `E:\perturb-eval` and paste the whole of `LAB_AGENT_PROMPT.md`. It starts the pipeline, checks it on a schedule, and messages you at each checkpoint.

**Or run it yourself:**

```powershell
& $py src\pipeline.py --stages S0,S1,S2,S3,S4
```

It is resumable: run the same command again after any stop.

## Controls (files in `E:\perturb-eval\control\`)

| File | Effect |
|---|---|
| `STOP` (create it) | Stops after the current batch; delete it and re-run to continue |
| `FROZEN` (create it after the dev review) | Required before test answers are judged; test generation continues meanwhile |
| `PAUSED_S?` (written by a failed gate) | Read it, fix the cause, delete it, re-run |

## Expected time

Estimates for an A5000; the pipeline measures and prints the real ETA in `results\progress.json` from the first stage.

| Stage | What | Prompts (both models) | Estimate |
|---|---|---|---|
| S0 | smoke test, 8 items | 70 | about 10 min, including model loading |
| S1 | pilot, 150 dev items, plus judge probes | 1,188 | about 30–40 min |
| S2 | rest of dev | 6,490 | about 1.5–2 h |
| S3 | **test core**, 2,679 items with null control | 21,584 | about 4–5 h → **headline results** |
| S4 | rest of test, 5,631 items | 37,040 | about 7–9 h (overnight) |

## Bring results back

```powershell
Compress-Archive -Path E:\perturb-eval\results -DestinationPath E:\perturb-eval-results.zip -Force
```

The main files are `results\report\report.md` and `summary.json`, `results\audit\*.txt`, `results\sonnet\agreement.md` and `results\DECISIONS.md`.
