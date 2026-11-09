> Current direction, 9 November 2026: start with [PROJECT_FULL_CONTEXT.md](PROJECT_FULL_CONTEXT.md) and [NEW_TEAMMATE_START.md](NEW_TEAMMATE_START.md). The owner approved the supplied ExamBench collection and a final written-answer experiment without pilots. The MCQ history below is preserved; it is not the active dataset-collection assignment.

# Project handover — current rules-based educational experiment

**Current delivered dataset (29 October 2026):** `data/educational-document-20261029/` contains **2,096 train / 1,002 validation / 1,000 test** originals, each with exactly one lexical and one syntactic rewrite. See its README and audit.json. Private lab ZIP: `scratch/educational-document-20261029-lab.zip`; code transfer ZIP: `scratch/educational-document-20261029-code.zip`.

**Later lab execution (owner-supplied summary):** baseline runs completed for Llama and Qwen with zero tokenizer exclusions. On test, original/mean-rewrite accuracy was 75.30%/75.45% for Llama and 87.10%/86.85% for Qwen. Raw predictions remain on the separate lab system; these figures were not independently recomputed here. Fine-tuning remains paused. The owner is now selecting open-response educational sources; see `reports/open_ended_selection_20261029/AUDIT.md` and the single-person `DATASET_COLLECTION_TASK.md`. No new question dataset or training run was created by that audit.

Generation and integrity auditing completed locally. Engineering-only full-input perturbations require at least three lexical edits and two sentence structural edits. The collection is predominantly RACE reading comprehension, with small MMLU, MedMCQA, AQuA and AGIEval cohorts. Passage rewriting is a changed protocol. Independent item review remains incomplete; the later model evaluation is summarized above. No fine-tuning ran. Failed strong-dataset attempts and intermediate datasets created in this chat were removed after verification. The pre-existing combined baseline and frozen science experiment are preserved.

**Everything below describes the previous baseline and its lab results. Its 4,700/1,000/1,754 counts are historical, not the new dataset.**

Updated **29 October 2026, Asia/Calcutta**. Read this file first when continuing
this project. It supersedes older handovers for the current rules-based work;
it does not supersede the frozen results of the earlier science experiment.

## 1. Objective and immediate state

**Evaluating and Improving the Reliability of Large Language Models Under Input
Perturbation.**

We test authentic educational multiple-choice questions and two rule-generated
rewrites of each question, then plan to test whether fine-tuning improves
reliability across those wordings. The models are Llama-3.1-8B-Instruct and
Qwen2.5-7B-Instruct, evaluated separately.

Current state:

- The combined educational collection is built and installed on the lab.
- Both model smoke tests and full validation/test baseline evaluations completed.
- Latest counts: **4,700 training, 1,000 validation, 1,754 test originals**.
- Every original has one lexical and one syntactic rewrite.
- **No fine-tuning has run for this current rules-based experiment.**
- **Fine-tuning is paused at the owner's request** pending the Phase 1
  comparison and stronger perturbation design described in section 14.
- Independent item-by-item equivalence/grammar review is not complete. The
  collection is automatically screened candidate material, not an expert-verified seal.
- The lab results below were supplied by the owner in this chat. Raw prediction
  files remain on the separate lab computer; they have not been copied here or
  independently recomputed from the supplied summary.

The user wants direct, simple implementation and short instructions. Avoid
unnecessary infrastructure, invented terminology, arbitrary acceptance thresholds,
extra dataset splits, and promises of error-free execution or publication.

## 2. Repository, branch and commits

- Repository: <https://github.com/utk1college/Perturb-Engine>
- GitHub account used for pushes: **utk1college**.
- Current development branch: **`codex/rule-based-benchmark`**.
- Development checkout: **`E:\Projects\Major_Project`**.
- Latest implementation commit before this handover: **`c29f4c3`**.

| Commit | What it changed |
|---|---|
| `2a5e9fa` | Consolidated experimental roles to train/validation/test only |
| `cf930a0` | Added pinned Llama/Qwen inference, metrics, private dataset bundle and lab scripts |
| `42e49b3` | Cleared stale cache override and checked full model configurations/weight shards |
| `f662f45` | Combined expanded evaluation, grammar fix, new data/work directory options |
| `c29f4c3` | Replaced fragile inline Python directory guard with native Windows PowerShell |

This document may be committed after `c29f4c3`; that does not change the Python
inference code. Verify actual HEAD with `git log -1 --oneline`.

## 3. Latest files and folders

Paths in this table are relative to the development checkout unless marked lab.

| Path | Purpose and status |
|---|---|
| `PROJECT_HANDOFF.md` | This current handover |
| `rule_benchmark/` | Current implementation; use this rather than older experiment code |
| `rule_benchmark/README.md` | Current workflow entry point |
| `rule_benchmark/DESIGN_PLAN.md` | Design and expansion history; distinguish plans from completed runs |
| `rule_benchmark/IMPLEMENTATION_STATUS.md` | Dataset/build snapshot; this handover adds subsequently completed lab results |
| `data/educational-expanded/README.md` | Current release counts, qualifications and exact lab commands |
| `data/educational-expanded/release_manifest.json` | Published split hashes, counts and private ZIP hash |
| `data/educational-expanded/question_ids.json` | All current question IDs, source identities and record hashes; no question text |
| `rule_benchmark/artifacts/combined-20261029/` | Current allocation/duplicate audit, added IDs, verification and local Qwen tokenizer audit |
| `scratch/educational-combined-final-20261029/` | Current complete local question files, manifest, additions and review table |
| `scratch/educational-combined-lab-20261029.zip` | **Current private transfer ZIP for the lab**, all three splits |
| `scratch/rules-expanded-20261028-final/` | Existing hash-locked source attempt bank used for expansion, including rejected/incomplete/simple candidates |
| `scratch/rules-v2-sources-20261028/` | Normalized 237,246-question source pool and acquisition provenance |
| `scratch/rules-sources-20261028/` | Earlier raw cached benchmark downloads |
| `scratch/combined-test-results.txt` | Local transcript of the 49-test suite |
| `REPORT_CONTEXT.md` | Long local historical conversation/research context; untracked, not the short current entry point |
| lab: `E:\perturb-inference\data\educational-expanded\` | Installed current text dataset |
| lab: `E:\perturb-inference\lab-results-expanded\` | **Authoritative current baseline predictions, protocol and metrics** |

`scratch/educational-expanded-20261029/` and
`scratch/educational-combined-20261029/` are intermediate expansion attempts, not
the released dataset. The final directory has **`combined-final`** in its name.

### Current implementation modules

| File in `rule_benchmark/` | Responsibility |
|---|---|
| `engine.py` | Authored lexical/syntactic transformations, parser preconditions, protected literal and symmetric option checks |
| `sources.py` | Benchmark source acquisition/normalization and source exclusions |
| `extended_sources.py` | AQuA/AGIEval additions, four/five-option adapters and source provenance |
| `build.py` | Original split/deduplication/generation attempt bank and coverage reports |
| `consolidate.py` | Historical conversion from extra roles to the three current splits |
| `expand_evaluation.py` | Current deterministic expansion; preserves training and old evaluation records |
| `prepare.py` | Review/export/seal workflow; a scientific seal requires actual recorded review |
| `lab_dataset.py` | Packs/unpacks private text ZIP; checks published and embedded hashes |
| `lab_inference.py` | Current paired-model preparation, GPU inference, resume, adapters and summary |
| `metrics.py` | Accuracy, flips, changed answers, strata and paired before/after intervals |
| `experiment.py` | Earlier sealed-data training/evaluation implementation; **integration work remains for the current lab protocol** |
| `run_lab.ps1` | Current Windows lab runner, cache checks, smoke and sequential full inference |
| `setup_lab.ps1`, `requirements-lab.txt` | Fresh Python 3.11/CUDA inference environment setup |
| `tests/` | 49 passing Python tests at the latest dataset/code build |

Do not use `build_config.json` alone to infer the latest released dataset:
it describes the earlier source-bank construction. Current release identity is
in `data/educational-expanded` and the combined dataset audit.

## 4. Current dataset and construction history

| Split | Originals | Rewrites | All versions |
|---|---:|---:|---:|
| Training | 4,700 | 9,400 | 14,100 |
| Validation | 1,000 | 2,000 | 3,000 |
| Test | 1,754 | 3,508 | 5,262 |
| **Total** | **7,454** | **14,908** | **22,362** |

Educational benchmark sources: **ARC, OpenBookQA, SciQ, RACE, AQuA, MMLU and
eligible English AGIEval subsets**. Source identities, revisions and official
source split labels remain in each record. Explanations/rationales are not model
input. MedQA was deferred; MedMCQA was investigated but **not added**.

The 237,246-question normalized source pool is not the exported dataset size.
Many questions lack applicable safe rules, have unsupported forms or are excluded.

The earlier three-split release had 4,700/126/313 originals (5,139 total).
After its baseline was inspected, the owner requested many more evaluation
questions and four-digit counts in every split. The current release adds
**2,315 originals: 874 validation and 1,441 test**. It retains every old record
in its old experimental split and keeps training **byte-identical**.

To reach 1,000 validation originals, **615 newly selected source-test questions**
were assigned to experimental validation before their new inference. They did
not enter training. Entire shared-passage groups were assigned together using
fixed hash order. These are experimental splits, not a claim to reproduce each
benchmark's standard leaderboard partition.

### What changed in rule eligibility

The expansion is mostly broader inclusion of **simpler existing rules**, not a
new source download or a dramatic increase in linguistic sophistication:

- `lexical.following`: “of the following” → “of these”; used in 2,269 additions.
- `syntactic.choice_fronting`: move the answer-list phrase to the front; used in
  2,267 additions, e.g. “Which of the following is correct?” →
  “Of the following, which is correct?”
- These were previously labeled `shallow_control`. The expansion explicitly
  admits them, prefers substantive candidates when available, and records IDs/rules.
- Spot checks found a parser error that moved the adverb “best” into the fronted
  list phrase. The rule was repaired, affected additions regenerated, and 16
  unsupported source constructions excluded. Regression tests were added.
- Previously evaluated records were retained unchanged.

Generation uses **authored rules, spaCy grammatical analysis and lemminflect**.
No generative LLM or LLM judge creates/accepts current rewrites. No similarity or
NLI acceptance threshold is used. The parser is a learned NLP component, so do
not describe the whole pipeline as having no learned components whatsoever.
Proposals do not receive the gold answer; all option checks are symmetric.

### Checks and limits

- Exactly three distinct normalized versions per retained group.
- Valid, unchanged four/five choices and reference letter.
- No duplicate normalized original-question/passage pairs in the combined release.
- Cross-split original/rewrite text and shared-passage checks pass.
- Additions are checked against existing normalized questions, all version texts
  and exact token multisets; 455 potential duplicate/overlap cases were excluded.
- Existing historical project-question exclusions came from the original bank.
- These checks **do not prove complete semantic uniqueness or meaning preservation**.
- Shared passages can contain multiple distinct questions. Statistical intervals
  may need passage clustering in addition to source-question clustering.
- `review_additions.csv` contains 4,630 rewrite rows for pending recorded review.
- Generic pack metadata describing “no regeneration” concerns packing; the
  expansion history above explicitly includes repaired/regenerated fronting text.

### Exact current bundle identity

Development file:
`E:\Projects\Major_Project\scratch\educational-combined-lab-20261029.zip`

Lab copy: `E:\educational-combined-lab-20261029.zip`

ZIP size: **3,324,839 bytes**.

SHA256:
`e274ea6b4884c8ed26d61d5102438c59c5391f068a6c2c50dc11de905b6bf932`

Split SHA256 values:

```text
train.jsonl       18536f09a0aa6693caf05b10fe570214af23e3d93caa991b374a9fb9d4fb6a1e
validation.jsonl  ee4d4c832827387859c37b590f805462319b39dcae0671cc022bf4288b4490c4
test.jsonl        c7e3315d468f26782be079dde8d31a50225d382eaf1aa5f1cda98e91a0dda820
```

Public GitHub files contain code, IDs, provenance and hashes. Full question text
is transferred privately: mixed benchmark/source terms do not establish blanket
public redistribution permission for all exam text and third-party passages.
Do not commit HF tokens, model weights, private ZIPs or raw split files.

## 5. Lab computer and environment

The lab is a **separate computer**. Tools running in the development checkout
cannot inspect its E: or D: drives. Lab facts below come from owner-pasted output.

| Item | Confirmed location/details |
|---|---|
| Current shell | **Windows PowerShell**, not WSL |
| Current checkout | `E:\perturb-inference` |
| Current Python | `E:\perturb-inference\.venv-inference\Scripts\python.exe` |
| Python version family | 3.11, created using installed Windows Python 3.11 |
| Current HF_HOME | `E:\hf-cache` |
| Current model cache | `E:\hf-cache\hub` |
| Active dataset | `E:\perturb-inference\data\educational-expanded` |
| Active run directory | `E:\perturb-inference\lab-results-expanded` |
| GPU | NVIDIA RTX A5000, 24 GB VRAM; 22.8 GiB free at checks |
| Driver reported | Windows driver 596.51; nvidia-smi reported CUDA capability 13.2 |
| Installed PyTorch CUDA | **12.6**; do not confuse driver capability with torch runtime |
| Earlier usable environment | `D:\phase2-redo-lab\.venv\Scripts\python.exe` — keep intact |
| Earlier model cache | `D:\phase2-redo-lab\hf-cache` — copied/reused during setup |

Confirmed installed stack:
`torch 2.8.0` CUDA build from cu126 index; `transformers 4.57.1`,
`accelerate 1.10.1`, `bitsandbytes 0.48.1`, `huggingface-hub 0.36.2`,
`peft 0.17.1`, `numpy 2.2.6`, `safetensors 0.6.2`, `tokenizers 0.22.1`.
Actual runtime versions are recorded in the prepared protocol/status files.

WSL could see the GPU but its system Python was 3.14.4 without torch. We chose
Windows and successfully ran both models there. Do not restart WSL setup.

Llama was initially blocked by missing cache/configuration and HF authorization.
The owner logged in successfully with a read token under `HF_HOME=E:\hf-cache`.
Both full model weight sets subsequently downloaded and inference succeeded.
The saved token name was `llama`; **the secret is not recorded in this handover**.
Qwen uses the same login/cache and did not require a separate gated-access grant.

## 6. Models, prompts and scoring

| Name | Repository | Pinned revision |
|---|---|---|
| Llama | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` |
| Qwen | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |

- Each model uses its native tokenizer chat template with
  `add_generation_prompt=True`, tokenized once with no additional BOS wrapping.
- A user message includes the required passage, question, all unchanged choices
  and an instruction to answer with one available letter. Gold is excluded.
- A–E must be distinct single tokens decoding to those letters.
- Inference scores the next token at the assistant start, computes log
  probabilities over the vocabulary, then takes argmax over **available** A–D or
  A–E letters. It is constrained letter scoring, not free-text generation/parsing
  or a claim of calibrated option confidence.
- Both models use 4-bit **NF4 double quantization, FP16 compute, SDPA**, one prompt
  per forward pass. Only one model process is loaded at a time.
- Common computational cap: **4,096 tokens**, with two-token reserve. No
  truncation. If any version exceeds the cap for either model, exclude the whole
  group from both. This is a resource budget, not a semantic-quality threshold.
- Latest lab preparation retained **all 4,700/1,000/1,754 groups, excluded 0**.
- Baseline evaluation covers validation/test only: **8,262 presentations per
  model, 16,524 across both**, excluding smoke probes. Training inputs are prepared
  but not baseline-evaluated. Training-set inference is optional and unnecessary
  for the held-out comparison.

Prepared JSONL files in the work directory contain **both models' token IDs**.
`protocol.json` records input/file hashes, code hash, versions, templates,
model revisions, eligibility and loading/scoring specifications. Each run writes
`identity.json`, `predictions.jsonl`, `metrics.json`, `status.json`.

Resume retains complete question groups and repairs only an interrupted final
group/write. Completed groups are flushed to disk. Smoke runs are isolated and
never enter final summaries. Status must be complete to enter `summary.csv`.

## 7. Metrics and interpretation

For N originals there are **2N original/rewrite pairs**, not 2N independent
source questions.

- Original accuracy: correct originals / N.
- Lexical and syntactic accuracy: correct answers in each family / N.
- Rewrite accuracy: correct rewrites / 2N.
- **Flip rate**: original-correct/rewrite-wrong pairs /
  (2 × number of correct originals). Undefined denominator is null/blank.
- **Answers changed**: original/rewrite prediction mismatches, including
  wrong-to-wrong changes; count and rate over 2N.
- JSON accuracy/rates are fractions; CSV `_pct` fields are percentages.
- Supplementary all-three-correct accuracy, source and subject summaries exist;
  these do not create additional experimental splits.

Do not confuse flip rate with answer-change rate. Accuracy can improve while
harmful flips still occur because some originally wrong answers become correct.

## 8. Completed current expanded baseline

Owner supplied the following `lab-results-expanded\summary.csv` values after
both full runs completed. Percentages below are rounded for reading.

| Model / split | N | Pairs | Original % | Rewrite % | Lexical % | Syntactic % | Harmful flips / denominator | Flip % | Changed / pairs | Changed % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama test | 1,754 | 3,508 | 57.0696 | 57.3546 | 56.6135 | 58.0958 | 91 / 2,002 | 4.5455 | 274 / 3,508 | 7.8107 |
| Llama validation | 1,000 | 2,000 | 57.8000 | 57.5500 | 57.2000 | 57.9000 | 55 / 1,156 | 4.7578 | 149 / 2,000 | 7.4500 |
| Qwen test | 1,754 | 3,508 | 76.0547 | 75.5416 | 75.4276 | 75.6556 | 57 / 2,668 | 2.1364 | 135 / 3,508 | 3.8483 |
| Qwen validation | 1,000 | 2,000 | 80.0000 | 79.7500 | 79.8000 | 79.7000 | 25 / 1,600 | 1.5625 | 58 / 2,000 | 2.9000 |

Test interpretation:

- Llama has 1,001 correct originals. Of 3,508 rewrite answers, 2,012 are correct.
  There are **91 harmful flips and 101 wrong-to-correct recoveries**: net +10
  correct rewrite answers relative to two copies of the original predictions,
  or **+0.2851 percentage points**. This is not a demonstrated significant gain.
- Qwen has 1,334 correct originals and 2,650 correct rewrites: **57 harmful flips,
  39 recoveries**, net −18 rewrite answers, or **−0.5131 percentage points**.
- Qwen is descriptively more accurate and less change-prone on this collection.
- Results show modest sensitivity, **not a large aggregate accuracy collapse**.
- The research question remains reliability; it does not require every rewrite
  to reduce accuracy. Do not force a desired negative result by tuning on test.
- Size alone does not establish novelty or publication worthiness. Most added
  transformations are mild. No confidence intervals have yet been computed for
  the supplied expanded baseline; inspect raw paired predictions for that work.

### Earlier smaller baseline — preserve as historical evidence

Lab folder: **`E:\perturb-inference\lab-results`**. Dataset: earlier
4,700/126/313 release; development ZIP `scratch/educational-lab-dataset.zip`.

| Model / split | Original % | Rewrite % | Flips / denominator | Changed / pairs |
|---|---:|---:|---:|---:|
| Llama test, N=313 | 63.8978 | 63.5783 | 19 / 400 | 49 / 626 |
| Llama validation, N=126 | 69.0476 | 67.0635 | 8 / 174 | 17 / 252 |
| Qwen test, N=313 | 76.0383 | 74.1214 | 22 / 476 | 42 / 626 |
| Qwen validation, N=126 | 79.3651 | 78.1746 | 4 / 200 | 8 / 252 |

The expanded release changed source/rule composition and retained the old items.
Do not interpret differences between these two pooled summaries as a model
improvement or a perturbation-method treatment effect.

## 9. Current lab commands and protection of existing results

The expanded baseline is **already complete**; the following are reference and
recovery commands, not a request to rerun completed work.

```powershell
Set-Location E:\perturb-inference
git status --short
git log -1 --oneline
Import-Csv .\lab-results-expanded\summary.csv | Format-List
```

Current runner invocation:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\rule_benchmark\run_lab.ps1 -DatasetZip E:\educational-combined-lab-20261029.zip -CacheRoot E:\hf-cache -DataDirectory data/educational-expanded -WorkDirectory lab-results-expanded
```

Add `-SmokeOnly` for smoke only. Full order is Llama validation, Llama test,
Qwen validation, Qwen test. Each model is a separate process. Smoke reruns reuse
their complete files. The runner checks model configs and safetensors shards,
downloads missing files online, and validates data/work-directory identity.

Before modifying Python code, dependencies or data, back up the lab results and
record actual HEAD. A fresh backup filename avoids overwriting an older archive:

```powershell
$backupPath = 'E:\baseline-expanded-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.zip'
Compress-Archive -LiteralPath .\lab-results-expanded -DestinationPath $backupPath
Get-FileHash -LiteralPath $backupPath -Algorithm SHA256
```

Also retain the dataset ZIP and installed split hashes. Copy the results archive
back to the development machine for independent analysis. Do not archive
`E:\hf-cache` into a public artifact: it contains credentials and model weights.

Recompute summary using the matching Python checkout/environment:

```powershell
& .\.venv-inference\Scripts\python.exe -m rule_benchmark.lab_inference summary --work lab-results-expanded
```

The guard hashes top-level Python files in `rule_benchmark/`, not just the Git
commit. Changing any of those files can invalidate an existing work directory;
dependency changes can do the same. Keep a matching code snapshot for old runs.
Documentation/PowerShell-only updates do not change that Python hash. Never
delete or edit protocol/hash checks merely to force a mismatched run to resume.

### Lab failures resolved

1. WSL lacked torch: switched to Windows Python 3.11 and created the E: environment.
2. Tokenizers were cached but model configs/weights were not fully available.
   Removed inherited `TRANSFORMERS_CACHE` override and added full-file checks.
3. Llama returned 401: owner obtained authorized HF login; full downloads succeeded.
4. Expanded-run inline Python guard failed under Windows PowerShell quoting with
   “too many values to unpack.” Fixed in **`c29f4c3`** using native PowerShell
   JSON/hash checks, tested for matching and mismatched datasets and paths with spaces.

Missing `hf_xet` fallback and `torch_dtype` deprecation messages were informational;
both models successfully loaded and ran. Do not upgrade dependencies mid-run just
to silence them. PowerShell parsing alone was insufficient to catch the earlier
native-argument bug; test actual Windows PowerShell execution of new wrappers.

## 10. Next work: fine-tuning is planned, not ready-to-run as one lab command

The owner wants to proceed to fine-tuning after baseline evaluation. The intended
comparison is, separately for Llama and Qwen:

1. Untouched model: current frozen baseline.
2. Original-only fine-tuning control: each original repeated three times.
3. Augmented fine-tuning: original + lexical + syntactic rewrite.

Each arm therefore has **14,100 presentations per epoch** before eligibility
changes. Equal presentations do not imply equal tokens; log actual token counts.
Train only on the 4,700 training originals; validation chooses settings. Keep
independent training seeds separate, use matching base revisions/precision and
reuse the current evaluated questions/prompts/scorer for before/after comparison.

Important implementation gap:

- `experiment.py` already has QLoRA, answer-token loss masking, original/augmented
  views, adapter saving/reload probes, evaluation and paired metrics helpers.
- Its initializer calls `prepare.frozen()` and requires a **reviewed `seal.json`**.
  The current private lab release is a candidate manifest, not that seal.
- Its prepared input layout is `inputs[view]`; current lab preparation is
  `inputs[model][view]`. Protocol fields/guards also differ.
- Its default cap is 2,048, whereas current baseline uses 4,096. Do not silently
  change cohort or prompts during integration.
- Therefore **do not issue `experiment train --work lab-results-expanded`**.
  It is not the compatible training protocol.
- Integrate a clear current-release training path, with honest review status,
  matching cohort/hash checks, validation selection and adapter reload smoke
  checks. Do not fabricate approvals or silently bypass a scientific seal.
- Older defaults are 2 epochs, learning rate 2e-5, rank 16, alpha 32, dropout .05,
  microbatch 1, gradient accumulation 16 and seeds 42/123/2026. These are existing
  engineering defaults, **not established optimal settings or a newly approved
  final plan for the expanded experiment**. Freeze the actual plan explicitly.
- Current `lab_inference.py` can load matching PEFT adapters with a distinct tag;
  it checks the adapter base repository and hashes adapter files. Verify training
  used the correct base revision too. No new adapter exists yet.

Success is reduced harmful flips without sacrificing original accuracy, and an
improvement beyond the original-only fine-tuning control. Negative or null results
are valid. Do not claim improvement before running the comparison.

## 11. Research/reporting limits that must survive handoff

- The owner has already inspected both old and expanded test summaries. Do not
  label the expanded results an untouched confirmatory test. Further method
  changes informed by those scores are exploratory; genuinely new confirmation
  requires an untouched evaluation set fixed before that evaluation.
- No independent full rewrite-equivalence review or proof of answer preservation.
- Simpler transformations dominate additions; rules-based generation is not by
  itself sufficient novelty. More questions do not automatically strengthen novelty.
- Benchmark questions may have appeared in model pretraining; split separation
  within this experiment is not proof of pretraining decontamination.
- Two rewrites from the same original are correlated; do not treat all versions
  as independent examples for significance tests. Account for shared passages.
- Source/subject composition can influence pooled results. The source/subject
  breakdowns in per-run `metrics.json` should accompany interpretation.
- Reputed benchmark provenance does not automatically verify generated rewrites
  or grant public redistribution rights for all source material.
- The four-digit split sizes were an owner reporting requirement, not a power
  calculation or validated statistical threshold.

## 12. Earlier project history: keep separate

The earlier science before/after experiment is complete and frozen on branch
**`codex/mixed-perturbation-recovery`**. Its preservation commit is
`c674e7685fb28296cabcb09ae44b315412cc56ec`.

Read **`phase2_v3/PROJECT_HANDOFF.md`** for that experiment's exact records:
1,000 train, 200 development, 500 test, 165 MMLU transfer, earlier qualification
work and the proposed one-run Qwen trial. Its generators included Qwen-generated
rewrites. It is **not** the current rules-only dataset, and its trained adapters
and results must not be attributed to the current engine.

Its separate protected lab checkout is **`D:\phase2-redo-lab\repo`**, pinned to
`6b93c1e61474ef410bdaad1b9008af0edcb8c7c4`; its artifacts are under
`phase2_artifacts_v3_recovery2`. **Do not pull or replace that checkout or alter
its environment.** Current work lives independently on E:.

`REPORT_CONTEXT.md`, around line 856, has the **“Implementation handoff — research
follow-up, 24 October 2026”** section. It records proposals motivating this
direction. Some current rules-based pipeline work is now implemented, but other
suggested experiment designs were not automatically implemented or validated.
The original custom MMLU engines in `src/`, the older science workflow, and the
current `rule_benchmark/` engine are distinct implementations.

Old v1 candidate builds were removed previously at the owner's request.
Completed earlier science results, original benchmark downloads and private
preservation records are historical evidence, not active dataset releases.
Do not indiscriminately delete unrelated/untracked artifacts or commit all of
`REPORT_CONTEXT.md`, `phase2_v3/`, `scratch/` or `data/`.

## 13. Verification status and continuation checklist

Completed locally: **49 Python tests**, including tiny actual CPU Llama/Qwen
forwards, metrics, interrupted-write recovery, data guards, four/five-option
handling, bundle checks and grammar regressions. Actual current ZIP was unpacked
and compared; all old records and training hashes were verified unchanged.
PowerShell guard fix was executed under Windows PowerShell, not merely parsed.

Completed on lab, as owner-reported: model downloads/access, CUDA smoke checks,
both tokenizers, zero cohort exclusions, both full expanded baselines.

Next agent should:

1. Read this handover and inspect current Git status/HEAD without changing the lab.
2. Obtain/back up raw expanded baseline predictions, protocol and summaries.
3. Preserve the exact dataset and matching code/environment before new changes.
4. Address the engine-strength concern and Phase 1 audit in section 14 before
   resuming fine-tuning; preserve the existing dataset and baseline.
5. Once ready, resolve/report review limitations, implement the compatible
   training path and run a small GPU train/save/reload/evaluate check.
6. Then run matched original-only and augmented arms, validation-based choices and
   paired final comparison; report uncertainty and source/rule composition.

## 14. Phase 1 comparison and dataset-strength concern — 29 October 2026

### Latest direction and status

The owner questioned whether the current dataset is too weak, pointed to
`E:\Projects\Major_Project\notebooks`, and said not to proceed to fine-tuning
without observing a drop. **Fine-tuning remains paused.** The comparison below
was investigated; proposed improvements are not implemented or validated.

The current collection is too mild to establish a broad linguistic stress test.
Expansion mainly increased coverage of simple transformations, not substantive
linguistic difficulty. This is a limitation of the current engineering choices.

### What was inspected

- `notebooks/Input_Perturbation.ipynb`, `Syntactic_Perturbation.ipynb` and
  `Pragmatic_Perturbation.ipynb`.
- The three corresponding `src/*_perturbation.py` engines.
- `benchmark/build_benchmark_dataset.py`, `build_benchmark_dataset_v2.py`,
  `run_inference.py`, `config.py` and `data/test_suite_v2.json`.
- The saved metrics and detailed predictions identified below.

The notebooks contain generation demonstrations and small MMLU integrations.
Accuracy figures below come from saved benchmark outputs, not a newly executed
notebook evaluation. Extracted notebook code is locally available in
`scratch/phase1-notebooks-audit.txt`.

### Main implementation differences

| Aspect | Phase 1 | Current rules-based experiment |
|---|---|---|
| Lexical | WordNet substitution of 1–3 content words | Restricted phrase replacements; most additions only change an answer-list reference |
| Syntactic | Voice conversion, sentence splitting and clause reordering | Narrower transformations; expansion dominated by choice-phrase fronting |
| Other changes | Typos and instruction framing/distraction | Excluded from the current two-family collection |
| Acceptance | SBERT threshold and NLI entailment predictions | Explicit grammar/literal/option checks, without SBERT/NLI acceptance cutoffs |
| Evaluation | Generated answers with letter extraction and some model-specific decoding | Available-letter next-token scoring for both models |
| Coverage | Earlier MMLU samples; some runs have missing perturbation families | Common complete groups across both models; broader educational source mix |

Of the **2,315 additions**, **2,269** use `lexical.following` and **2,267** use
`syntactic.choice_fronting`. These are legitimate but usually mild changes.
The counts are in `rule_benchmark/artifacts/combined-20261029/dataset_audit.json`.

The older WordNet code samples candidates across senses, comparing them to the
first source synset rather than establishing contextual sense. Reconstruction
can also lose inflection. Larger changes can therefore introduce meaning or
grammar errors, which must not be mistaken for valid robustness challenges.

### Finding 1: an archived large drop compares different subsets

`v1_archive/LLAMA3_8B_EVALUATION_CONCLUSION.md` compares **296/500 = 59.20%**
original accuracy with **75/144 = 52.08%** syntactic accuracy. The apparent
7.12-percentage-point difference uses different question sets.

Recalculated from
`v1_archive/benchmark/results/metrics_detailed_llama3-8b.csv`, on the **same 144
questions** that actually have syntactic rewrites:

- Original: **78/144 = 54.17%**.
- Syntactic: **75/144 = 52.08%**.
- Matched drop: **2.08 percentage points**.
- Harmful flips: **10/78** originally correct cases; 7 recoveries offset the loss.

There is also a model-identity discrepancy: the conclusion title says Llama 3.1,
but metadata in
`v1_archive/benchmark/results/inference_results_llama3-8b.json` identifies
**`meta-llama/Meta-Llama-3-8B-Instruct`**. That archived run is not verified as the
current pinned Llama 3.1 model. The archived files were inspected, not rewritten.

### Finding 2: Phase 1 did not always show a large net accuracy drop

The later complete-coverage Llama 3.1 run contains 500 questions in every family:

| Family | Original correct / 500 | Rewrite correct / 500 | Matched drop, percentage points | Harmful flips |
|---|---:|---:|---:|---:|
| Lexical | 289 | 287 | 0.40 | 18 |
| Syntactic | 289 | 289 | **0.00** | 30 |
| Pragmatic | 289 | 285 | 0.80 | 16 |

Sources: `benchmark/results/metrics_detailed_v2_llama3.1-8b.csv` and
`benchmark/results/metrics_summary_v2_llama3.1-8b.csv`.

The saved Qwen Phase 1 output shows larger numerical lexical/syntactic drops:

| Family | Original correct / 500 | Rewrite correct / 500 | Matched drop, percentage points | Harmful flips |
|---|---:|---:|---:|---:|
| Lexical | 331 | 318 | 2.60 | 32 |
| Syntactic | 331 | 316 | 3.00 | 44 |
| Pragmatic | 331 | 332 | −0.20 (gain) | 15 |

Sources: `benchmark/results/metrics_detailed_qwen2.5-7b.csv` and
`benchmark/results/metrics_summary_qwen2.5-7b.csv`.

Statistical significance was not established by this inspection. Model versions,
source samples, prompts, scoring and loading settings differ; these results do
not isolate the causal effect of changing the engine. The archived Llama run and
later complete-coverage Llama run are different records.

### Finding 3: old acceptance gates let invalid rewrites through

Actual examples in `benchmark/data/test_suite_v2.json`, marked validated with
SBERT/NLI acceptance, include:

- Mathematical **“abelian group” → “abelian grouping”**.
- **“Statement 1” → “Command 1”**.
- **“A multiplicative identity is had Statement 1 | Every field is also a ring
  Statement 2 | by every ring.”**
- **“A homomorphism of G is existed there …”**.

These examples demonstrate that old acceptance gates did not guarantee correct
grammar or domain-specific meaning. They do not prove every old rewrite was bad
or quantify how much of its drop came from invalid text. That requires reviewing
the actual prediction-changing pairs.

### Proposed engineering response — not yet implemented

1. **Keep existing simple rules as reference cases.** Report rule-level results
   within the same train/validation/test structure, rather than letting simple
   cases obscure substantive transformations in a pooled average.
2. **Strengthen lexical changes:** context-specific phrase mappings and
   sense-constrained synonyms, with inflection preserved and technical terms,
   quantities, entities, negation and logical operators protected. Avoid
   unrestricted WordNet sampling and unverified similarity thresholds.
3. **Strengthen syntax:** broader active/passive transformations, movement of
   conditional/temporal clauses, and splitting/joining explicitly independent
   clauses. Preserve participants, scope, conditions and references; skip
   unsupported constructions.
4. **Audit matched examples before accepting each transformation family:**
   grammar, requested information, meaning and answer preservation. Similarity,
   NLI scores or a measured accuracy drop alone do not certify validity.
5. **Develop using training questions, then freeze rules** and evaluate untouched
   questions with the current scorer and matched denominators. Existing inspected
   test results remain exploratory history. No extra experimental split is needed.
6. **Report effects by transformation and source**, including harmful flips,
   recoveries and paired uncertainty, accounting for shared originals/passages.

No LLM generator or judge is proposed. New engine/dataset work requires a new
recorded release and compatible results directory; the current evaluated release
and its baseline must remain intact. A stronger valid engine may expose larger
drops, but the size or direction of the effect is not established in advance.
