# Copy-paste lab runbook

Artifact directory: `phase2_artifacts_v3_recovery2`. Keep `phase2_artifacts_v3` and `phase2_artifacts_v3_recovery1` for diagnosis.

## 1. Update and preflight

```powershell
$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
Set-Location 'D:\phase2-redo-lab\repo'
$active = Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'phase2' }
if ($active) { throw 'A Phase 2 Python process is still running.' }
$changes = git status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Tracked local changes exist.' }
git fetch origin
git switch codex/mixed-perturbation-recovery
git pull --ff-only origin codex/mixed-perturbation-recovery
git log -1 --oneline
& .\phase2_v3\lab\Run.ps1 -Stage Preflight -Work phase2_artifacts_v3_recovery2
```

## 2. Generate qualification candidates

```powershell
Set-Location 'D:\phase2-redo-lab\repo'
& .\phase2_v3\lab\Overnight.ps1 -Stage DataQualification -Work phase2_artifacts_v3_recovery2
```

Monitor:

```powershell
Set-Location 'D:\phase2-redo-lab\repo'
Get-Content .\phase2_artifacts_v3_recovery2\overnight\status.json -Raw
Get-Content .\phase2_artifacts_v3_recovery2\overnight\output.log -Tail 30
Get-Content .\phase2_artifacts_v3_recovery2\overnight\error.log -Tail 30
```

At `ready_for_review`, send:

```text
D:\phase2-redo-lab\repo\phase2_artifacts_v3_recovery2\qualification-review.zip
D:\phase2-redo-lab\repo\phase2_artifacts_v3_recovery2\data\qualification_candidate_audit.json
```

At `failed`, send `status.json`, both log tails, and `data\qualification.bank.json`. Generation stops early if fewer than 10 candidate groups survive the first 200 scanned questions.

## 3. Import qualification review

Put the returned ZIP at `D:\phase2-redo-lab\qualification-recovery2-reviewed.zip`.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location 'D:\phase2-redo-lab\repo'
$review = 'D:\phase2-redo-lab\qualification-recovery2-reviewed'
if (Test-Path -LiteralPath $review) { throw 'Review extraction path already exists.' }
Expand-Archive -LiteralPath 'D:\phase2-redo-lab\qualification-recovery2-reviewed.zip' -DestinationPath $review
& .\phase2_v3\lab\Run.ps1 -Stage ReviewQualification -Work phase2_artifacts_v3_recovery2 -Responses $review
Get-Content .\phase2_artifacts_v3_recovery2\qualification_gate.json -Raw
```

Continue only if `accepted` is `true`. If false, send `qualification_gate.json`; do not override the gate or lower thresholds.

## 4. Generate main candidates

```powershell
Set-Location 'D:\phase2-redo-lab\repo'
& .\phase2_v3\lab\Overnight.ps1 -Stage DataMain -Work phase2_artifacts_v3_recovery2
```

Use the monitor commands from step 2. At `ready_for_review`, send `main-review.zip` and the four audit files under `phase2_artifacts_v3_recovery2\data` named `train_candidate_audit.json`, `dev_candidate_audit.json`, `test_candidate_audit.json`, and `transfer_candidate_audit.json`.

## 5. Import main review

Put the returned ZIP at `D:\phase2-redo-lab\main-recovery2-reviewed.zip`.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location 'D:\phase2-redo-lab\repo'
$review = 'D:\phase2-redo-lab\main-recovery2-reviewed'
if (Test-Path -LiteralPath $review) { throw 'Review extraction path already exists.' }
Expand-Archive -LiteralPath 'D:\phase2-redo-lab\main-recovery2-reviewed.zip' -DestinationPath $review
& .\phase2_v3\lab\Run.ps1 -Stage ReviewMain -Work phase2_artifacts_v3_recovery2 -Responses $review
Get-Content .\phase2_artifacts_v3_recovery2\data\seal.json -Raw
Get-Content .\phase2_artifacts_v3_recovery2\data\main_quality.json -Raw
```

Targets: 1,000 train, 200 development, 500 primary test, 200 transfer. Hard minimums: 700/150/350/150. Each retained group has two jointly accepted perturbations. Freeze stops below a minimum.

## 6. Train and evaluate both models

```powershell
Set-Location 'D:\phase2-redo-lab\repo'
& .\phase2_v3\lab\Overnight.ps1 -Stage Training -Work phase2_artifacts_v3_recovery2
```

Monitor:

```powershell
Get-Content .\phase2_artifacts_v3_recovery2\overnight\status.json -Raw
Get-Content .\phase2_artifacts_v3_recovery2\overnight\output.log -Tail 40
Get-Content .\phase2_artifacts_v3_recovery2\overnight\error.log -Tail 40
```

If status is `needs_audit`, send `pilot_gate.json` and `selections\pilot-qwen.json`. If status is `complete`, both models finished base evaluation, clean/augmented/consistency fine-tuning, three-seed final evaluation, reporting and packaging.

## 7. Inspect results

```powershell
Set-Location 'D:\phase2-redo-lab\repo'
Get-Content .\phase2_artifacts_v3_recovery2\reports\RESULTS.md -Raw
Get-Content .\phase2_artifacts_v3_recovery2\bundles\checksums.json -Raw
& .\phase2_v3\lab\Run.ps1 -Stage Demo -Model qwen -Work phase2_artifacts_v3_recovery2
```

Required outputs:

```text
phase2_artifacts_v3_recovery2\reports\RESULTS.md
phase2_artifacts_v3_recovery2\reports\metrics.csv
phase2_artifacts_v3_recovery2\reports\statistics.json
phase2_artifacts_v3_recovery2\bundles\checksums.json
```

Do not pull code, edit configuration, edit reviews or change frozen data between steps 2 and 7. Resume an interrupted stage by running the same command again.
