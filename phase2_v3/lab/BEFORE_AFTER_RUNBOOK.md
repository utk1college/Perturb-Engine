# Continue the plain before/after experiment

Use the existing lab checkout and frozen `phase2_artifacts_v3_recovery2`.
This update adds a continuation script; it uses the existing trainer and A/B/C/D
scorer. The existing data, source lock, failed pilot, and old runs are preserved.
Do not use the old `Overnight.ps1 -Stage Training` for this continuation.

## 1. Install once

Copy `phase2-before-after-update.zip` to `D:\phase2-redo-lab\`.
Run this block in the lab PowerShell terminal. It does not pull Git or replace
any existing files. If already installed, skip to step 2.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location 'D:\phase2-redo-lab\repo'
$updateZip = 'D:\phase2-redo-lab\phase2-before-after-update.zip'
if (-not (Test-Path -LiteralPath $updateZip)) { throw "Missing $updateZip" }
$newFiles = @(
    'phase2_v3\lab\before_after.py',
    'phase2_v3\lab\before_after_metrics.py',
    'phase2_v3\lab\BeforeAfter.ps1',
    'phase2_v3\lab\BEFORE_AFTER_RUNBOOK.md',
    'phase2_v3\lab\before_after_files.json',
    'phase2_v3\tests\test_before_after.py'
)
foreach ($file in $newFiles) {
    if (Test-Path -LiteralPath $file) { throw "Already exists: $file. Do not overwrite; inspect the installed version." }
}
Expand-Archive -LiteralPath $updateZip -DestinationPath '.'
$manifest = Get-Content '.\phase2_v3\lab\before_after_files.json' -Raw | ConvertFrom-Json
foreach ($entry in $manifest.PSObject.Properties) {
    $actual = (Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $entry.Value) { throw "Update file hash mismatch: $($entry.Name)" }
}
& 'D:\phase2-redo-lab\.venv\Scripts\python.exe' -m unittest discover -s phase2_v3/tests -p test_before_after.py -v
if ($LASTEXITCODE -ne 0) { throw 'Continuation CPU tests failed. Send the output before launching.' }
```

## 2. Start in the background

```powershell
$ErrorActionPreference = 'Stop'
Set-Location 'D:\phase2-redo-lab\repo'
& '.\phase2_v3\lab\BeforeAfter.ps1' -Work phase2_artifacts_v3_recovery2
```

The worker uses GPU 0 and the existing 18-thread settings. Remote Desktop may
be disconnected; keep the computer on and the Windows user logged in.

The stages run in this order:

1. Verify frozen data and imported source hashes; tag the pilot's exact lab Git
   commit locally. Save the continuation source snapshot and pilot appendix.
   Check source identity, exact overlap and near-duplicates across retained
   originals and rewrites. Freeze `before_after/protocol.json` and its short
   human-readable `PROTOCOL.md`.
2. Evaluate unchanged Qwen and Llama on dev. Reuse a complete matching old base
   evaluation by copying it; leave old partial evaluations untouched.
3. Train augmented Qwen and Llama with learning rates `2e-5`, `5e-5`, `1e-4`,
   seed 42, all 1,000 training groups; compare checkpoints after epochs 1 and 2
   on dev. Save loss, answer-score changes and prediction changes for diagnosis.
4. Freeze one selected configuration per model in `before_after/final_config.json`.
5. Train each chosen configuration on all 1,000 training groups with seeds
   42, 123 and 2026. All six final runs finish before final evaluation starts.
6. Evaluate both unchanged models and all six fine-tuned models on the same
   500 test and 165 transfer questions; save all A/B/C/D scores and predictions.
7. Write per-model before/after results, per-seed results and paired source-question
   confidence intervals. The failed pilot remains an appendix and protocol amendment.

Selection uses highest dev joint accuracy among configurations whose original
accuracy is at least the base dev accuracy minus 1 percentage point. Ties prefer
higher original accuracy, then fewer epochs, then lower learning rate. Final
seed results are all reported; no seed is selected for being the best.

An outcome is **improved** when the joint-change CI is entirely above zero and
the original-accuracy CI is entirely above -1 point. It is **deteriorated** when
the joint-change CI is entirely below zero or the original-accuracy CI is entirely
below -1 point. Otherwise it is **inconclusive**. No equivalence margin is used.
These are separate per-model conclusions. Transfer is reported separately.

## 3. Check progress

```powershell
Set-Location 'D:\phase2-redo-lab\repo'
$statusFile = '.\phase2_artifacts_v3_recovery2\before_after\overnight\status.json'
if (-not (Test-Path -LiteralPath $statusFile)) { throw 'Worker has not written status yet; check the launcher output.' }
$runStatus = Get-Content -LiteralPath $statusFile -Raw | ConvertFrom-Json
$runStatus | Format-List
Get-Content -LiteralPath $runStatus.output_log -Tail 25
Get-Content -LiteralPath $runStatus.error_log -Tail 25
```

Each launch has separate timestamped logs. A status of `complete` for the default
`all` stage means the final report was generated. If `failed`, send the status
and log tail. A split-audit failure also produces `before_after/split_audit.json`
with the flagged pairs. It does not edit the data or automatically remove questions.
Do not change thresholds or the frozen files to make a failed check pass.

## 4. Results

```powershell
Set-Location 'D:\phase2-redo-lab\repo'
Get-Content '.\phase2_artifacts_v3_recovery2\before_after\reports\RESULTS.md' -Raw
```

Share `RESULTS.md` and `statistics.json` from that reports folder. `per_seed.csv`
has each seed's metrics, differences and CIs. Raw predictions are in
`before_after/evaluations`; final model artifacts are under
`runs/before-after-final-<model>-<seed>/`.

For an interrupted continuation, first confirm no lab job is still running,
then repeat step 2. Matching completed runs/evaluations are reused and partial
continuation runs are resumed by the existing trainer. Once `final_config.json`
exists, the default continuation skips tuning. Old pilot and incomplete old runs
remain untouched.
