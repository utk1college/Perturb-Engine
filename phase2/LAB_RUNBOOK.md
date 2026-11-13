# Phase 2 lab runbook — repaired data v2

Current stage: v2 reviewed and frozen. Qwen's retry trained successfully; scores differed because the training wrapper applied BF16 autocast and raw reload did not. Recover the saved pilot; do not repeat training, Data, review, or Freeze.

## Current action: verify the saved pilot, then tune

```powershell
& {
$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
Set-Location -LiteralPath 'D:\phase2-redo-lab\repo'
if ((git branch --show-current) -ne 'codex/phase2-redo') { throw 'Wrong branch.' }
git pull --ff-only origin codex/phase2-redo
if ($LASTEXITCODE -ne 0) { throw 'Pull failed.' }
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage RecoverPilot -Model qwen
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Tune -Model qwen
}
```

RecoverPilot reuses the saved adapter and checks its scores against retained trained-model scores. It does not train, move files, or modify frozen data. Original failure evidence remains; new diagnostics are in `runs\pilot-qwen\reload_parity.autocast.json`. Tune starts only after successful recovery. Run uses the owned D-drive cache; shared `E:\HF_CACHE` remains untouched and is not covered by cleanup.

All model scoring and generation now explicitly use matching mixed precision. Answer agreement and the existing 0.02 score tolerance are still required. Local tests cannot replace GPU verification; failed recovery stops before Tune. Do not pull/change code while Tune runs.

The following data steps are historical setup, not instructions to rerun now.

## 1. Pull and launch repair now

Paste in a lab PowerShell terminal. Do not run while another Phase 2 job is active.

```powershell
$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
Set-Location -LiteralPath 'D:\phase2-redo-lab\repo'
if ((git branch --show-current) -ne 'codex/phase2-redo') { throw 'Wrong branch; stop here.' }
git pull --ff-only origin codex/phase2-redo
if ($LASTEXITCODE -ne 0) { throw 'Pull failed; stop here.' }
& .\phase2\lab\RepairData.ps1
```

Tests run first, then a separately pinned v2 protocol and hidden data worker start. Old `phase2_artifacts` remains untouched. New output: `phase2_artifacts_v2`. Cached downloads are reused; expanded source pools are rescanned. Keep the machine powered on; remote desktop may disconnect. Sleep is temporarily prevented.

## 2. Check progress

```powershell
Set-Location -LiteralPath 'D:\phase2-redo-lab\repo'
Get-Content .\phase2_artifacts_v2\overnight\status.json
Get-Content .\phase2_artifacts_v2\overnight\output.log -Tail 20
Get-Content .\phase2_artifacts_v2\overnight\error.log -Tail 20
```

Status: `running`, `ready_for_review`, or `failed`. During generation, `data\build_status.json` gives scanned rows and accepted pairs. Source ETA applies only to the current scan. If interrupted, rerun `RepairData.ps1` after the previous process stops. Matching checkpoints resume. Do not pull/edit code mid-run.

## 3. Review gate — stop here until reviewed

When ready, send `review.csv`, `build_audit.json` and `source_audit.json` from `D:\phase2-redo-lab\repo\phase2_artifacts_v2\data`.

Do not copy the old partial review into v2. Required rows need decisions, reviewer identity and rejection reasons. Label AI-assisted review as such; it is not human review. Minimums remain train 500, development 200 and test 500, after rejection.

## 4. After review approval only

Install the reviewed CSV at `phase2_artifacts_v2\data\review.csv`, preserving the original first. Run commands separately; stop on errors:

```powershell
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Freeze
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Pilot -Model qwen
# Inspect/share runs\pilot-qwen\manifest.json before long runs.
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Tune -Model qwen
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Tune -Model llama
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Seal
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Final
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Report
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Demo -Model qwen
```

No code/config updates during training or final evaluation. Models: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. Compare base, clean-only QLoRA and original-plus-syntactic QLoRA, with three training seeds. Improvement is measured, not guaranteed.

## 5. Publish and clean up — only after final results

```powershell
& .\phase2\lab\Run.ps1 -Work phase2_artifacts_v2 -Stage Package
& .\phase2\lab\Publish.ps1 -Work phase2_artifacts_v2 -GitName 'YOUR NAME' -GitEmail 'YOUR GITHUB EMAIL' -Tag 'phase2-redo-v2'
# Only after upload/download verification succeeds:
& .\phase2\lab\Cleanup.ps1 -Work phase2_artifacts_v2 -BackupRoot 'E:\phase2-redo-backup-v2'
```

Publishing asks for a temporary GitHub token at a masked prompt. Cleanup verifies remote bundles and a second backup before deleting the entire owned `D:\phase2-redo-lab` folder, including old drafts, venv and cache. Do not clean up now. Revoke the GitHub token after verified publication.

## Method and terms

Syntax changes sentence structure, not scientific facts. V2 uses set-restriction fronting (`Which of the following…?` → `Of the following, which…?`) and movement of complete conditional/causal clauses. Legacy voice conversion and splitting are disabled for v2; Phase 1 files are unchanged.

SBERT scores meaning similarity; it is not proof of equivalence. NLI predicts whether each wording entails the other. For questions it is recorded as advisory, not automatic approval. Structural checks protect notation/context; review remains mandatory.

Sources cover all 57 MMLU subjects. Development uses validation plus official dev examples; training uses auxiliary training; final testing uses test. Auxiliary training labels may be unknown. Selection uses fixed source order and rule eligibility, never model scores. This measures a controlled syntactic subset, not full-MMLU performance or arbitrary-syntax robustness. Bounded duplicate screening does not prove zero paraphrase leakage or absence of model pretraining exposure.

Checkpoint = saved progress for recovery. Freeze = hash-lock reviewed data. Pilot = short hardware/training test. QLoRA = train small adapters while keeping a quantized base model. Joint accuracy = both the original and its syntactic version answered correctly. Clean control = fine-tuning without augmentation, needed to separate generic fine-tuning effects from augmentation effects.
