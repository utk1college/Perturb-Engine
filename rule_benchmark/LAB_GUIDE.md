# Llama and Qwen: lab inference

This evaluates **Llama-3.1-8B-Instruct** and **Qwen2.5-7B-Instruct** separately on
the same validation/test groups, with original + lexical + syntactic versions.
Training remains separate; no extra experimental split is created.

The release contains 4,700 training, 126 validation and 313 test originals.
The text is automatically screened rule-generated material, not independently
expert-reviewed. Schema, exact split/passage separation, options and hashes pass.
Two flagged near-duplicate pairs are both in training; their numerical facts or
country-overlap assignments differ. They do not introduce held-out leakage.
Broader semantic deduplication and rewrite equivalence are not proven.

## Fast path: reuse the working lab Python without changing it

1. Copy `educational-lab-dataset.zip` from the supplied private artifact to
   `D:\educational-lab-dataset.zip`. GitHub contains IDs/hashes, not all source text.
2. Clone into a **new** directory. Keep the earlier pinned lab checkout intact.

```powershell
git clone --branch codex/rule-based-benchmark --single-branch https://github.com/utk1college/Perturb-Engine.git D:\perturb-inference
cd D:\perturb-inference
powershell -NoProfile -ExecutionPolicy Bypass -File .\rule_benchmark\run_lab.ps1 -DatasetZip D:\educational-lab-dataset.zip -PythonExe D:\phase2-redo-lab\.venv\Scripts\python.exe -CacheRoot D:\phase2-redo-lab\hf-cache -Offline -SmokeOnly
```

The fast path **does not install or upgrade** anything in the old environment.
It needs a working CUDA torch, Transformers supporting these models, Accelerate,
bitsandbytes, NumPy and Hugging Face Hub. The previously used lab versions include
torch 2.8.0+cu126, Transformers 4.57.1 and bitsandbytes 0.48.1. Installed dependency
versions are recorded at preparation and must remain identical for that run.

Both models must already be cached at the specified revisions. Llama requires
authorized access to its gated Hugging Face repository if it is not cached.
Qwen's pinned weights also need to be present for `-Offline`.
If downloads are needed, omit `-Offline`; set up the authorized HF account locally
with `hf auth login` and accept the [Llama access terms](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct).
Never paste a token into a script, Git or chat. Set CacheRoot on every invocation.

After both smoke runs finish, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\rule_benchmark\run_lab.ps1 -DatasetZip D:\educational-lab-dataset.zip -PythonExe D:\phase2-redo-lab\.venv\Scripts\python.exe -CacheRoot D:\phase2-redo-lab\hf-cache -Offline
```

The script runs each model in a separate Python process. It evaluates validation
and test, writes metrics automatically and ends with `lab-results/summary.csv`.
It does not evaluate the training set. Rerun the same command after an interruption:
completed groups are reused, and an incomplete final group is recomputed.

When CacheRoot is supplied, the script clears an inherited TRANSFORMERS_CACHE
override so every loader uses that cache. Before inference it checks both pinned
model configurations and every safetensors weight shard. Without `-Offline`,
missing files are downloaded before loading the models. A tokenizer cache alone
is not enough to run a model. Updating this PowerShell-only check does not change
prepared token IDs or invalidate an existing Python inference protocol.

## Fresh environment if the fast path is unavailable

Python 3.11 and a working NVIDIA driver compatible with CUDA 12.6 are required.
The setup creates only `.venv-inference` inside the new checkout. PyTorch's
[official previous-version instructions](https://pytorch.org/get-started/previous-versions/)
provide the torch 2.8.0/cu126 installation used here.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\rule_benchmark\setup_lab.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\rule_benchmark\run_lab.ps1 -DatasetZip D:\educational-lab-dataset.zip -CacheRoot D:\phase2-redo-lab\hf-cache -SmokeOnly
```

After smoke passes, repeat the second command without `-SmokeOnly`. If Python
3.11 is not registered with `py`, supply `setup_lab.ps1 -PythonExe` with its exact
executable path. Do not use the dataset-building requirements for inference.
No spaCy model, rewrite generator, sentence embedding model or NLI model is needed.

## What the runner does

- Checks the ZIP against published hashes and validates all three data files.
- Loads both pinned tokenizers before loading any model weights.
- Uses each tokenizer's native chat template with `add_generation_prompt=True`.
  It never adds an extra BOS or wraps already templated text a second time.
- Presents the required passage, question, all unchanged options and a request
  for one answer letter. The gold letter is never included in the prompt.
- Verifies that A-E are distinct single tokens that decode to those letters.
- Computes full-vocabulary next-token log probabilities, then chooses the
  highest-scoring **available** option: A-D for four choices, A-E for five.
  It does not parse free-text answers or require sampled generation to follow
  instructions. Letter probabilities are not a claim of calibrated confidence.
- Uses NF4 double quantization and FP16 compute consistently for both models
  and later adapter comparisons. One prompt per forward limits memory use.
- Applies a 4,096-token computational budget with no truncation. If any version
  exceeds it under either tokenizer, excludes that complete group for both models.
  Reports exclusions and eligible counts before inference. Source counts above
  are pre-tokenization counts; final evaluated counts are in protocol.json.
- Locks the prepared token IDs, dataset/code/dependency hashes, model revisions
  and chat templates in `lab-results/protocol.json`. Do not change checkout or
  dependencies while resuming that run; use a new work directory if changing them.

Model references:
[Llama official template usage](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct),
[Qwen official template usage](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).

## Results and definitions

For each complete non-smoke run:

```text
lab-results/runs/llama-test-base/predictions.jsonl
lab-results/runs/llama-test-base/metrics.json
lab-results/runs/llama-test-base/status.json
lab-results/runs/qwen-test-base/...
lab-results/summary.csv
```

Predictions include all option scores, chosen letter, gold letter, view, source,
subject and input hash. Only `status: complete` runs enter the summary. Smoke
results use separate directories and never enter final metrics.

- **Accuracy:** originals, lexical rewrites and syntactic rewrites separately,
  plus mean rewrite accuracy. In JSON these are fractions; summary columns ending
  in `_pct` are percentages.
- **Flip rate:** original-correct/rewrite-wrong pairs divided by all pairs whose
  original was correct. With two rewrites, denominator = 2 × correct originals.
  Undefined denominators remain null/blank, not zero.
- **Answers changed:** every original/rewrite prediction mismatch, including
  wrong-to-wrong, reported as a count and percentage over 2 × evaluated groups.

Source/subject summaries do not create more splits. Supplementary all-three-
correct accuracy is included in JSON. Llama and Qwen results stay separate.

To recompute summary without loading weights:

```powershell
python -m rule_benchmark.lab_inference summary --work lab-results
```

## After fine-tuning

Reuse the same prepared work directory, prompt/scorer and evaluated group IDs.
Never change precision or regenerate the questions between before/after runs.
Use an adapter trained from the matching pinned base model and a distinct tag:

```powershell
python -m rule_benchmark.lab_inference run --work lab-results --model llama --split test --adapter D:\ADAPTER_DIRECTORY --tag augmented-seed42 --offline --resume
python -m rule_benchmark.metrics --before lab-results/runs/llama-test-base/predictions.jsonl --after lab-results/runs/llama-test-augmented-seed42/predictions.jsonl --output lab-results/llama-before-after.json
```

Use the actual lab Python executable rather than a different global `python`.
For Qwen, replace both model/directory names consistently. The adapter config's
base model must match; weight hashes become part of run identity. Keep independent
final seed runs separate. The metrics CLI supports matched seed lists and paired
question bootstrap intervals. Training must use the validation set for choices;
once test scores influence method changes, later same-test comparisons are
exploratory. A successful command is not evidence that every rewrite is valid.

## Checks performed here

Actual tiny CPU Llama/Qwen2 architecture forwards exercise inference, metric
calculation and interrupted-write recovery. Bundle unpack/hash checks, split
validation, five-option handling, common eligibility and data-corruption checks
are tested. Both PowerShell scripts parse correctly. The real pinned Qwen
tokenizer passes label/template checks. Access to the real pinned Llama tokenizer
was unavailable here. No production 7B/8B GPU inference or scientific accuracy
result is claimed; the lab smoke stage is required before the full run.
