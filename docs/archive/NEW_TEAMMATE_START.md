# Start here: final written-answer experiment

Updated 9 November 2026. Read `PROJECT_FULL_CONTEXT.md` first. It contains the research history, results and current owner decisions. This file gives the implementation assignment.

## Get the code

```powershell
git clone --branch codex/rule-based-benchmark --single-branch https://github.com/utk1college/Perturb-Engine.git
cd Perturb-Engine
git status -sb
```

Use `codex/rule-based-benchmark`, not `main`. Older MMLU and science experiments are evidence to preserve. This branch contains the rule-based MCQ implementation to reuse where appropriate; it does not yet contain a finished written-answer pipeline.

## Get the supplied dataset separately

The owner must send `teammates_work/exambench_formatted.jsonl` as an ordinary file. Place it at that same relative path in your clone. Full question/answer text is not included in Git. Do not substitute a fresh download of the whole upstream dataset: we need the exact selected 10,000 records.

Expected SHA-256:

```text
ae293c19d466a4850a86e6b86180599eaaf640e0cf88b5e805b93ebb746efe46
```

Verify after transfer:

```powershell
Get-FileHash -Algorithm SHA256 .\teammates_work\exambench_formatted.jsonl
```

The teammate's README and formatting report are versioned in `teammates_work/`. The CSV is a second representation and is optional for implementation. The formatter script and original selected-input CSV were not supplied; their absence is documented, not a reason to wait before planning around the delivered JSONL.

## Current decisions

- Proceed with ExamBench. Synthetic origin and unverified reference correctness must be disclosed, but the earlier requirement to replace it with official CBSE material is no longer the task.
- Use supplied responses as reference answers for originals and their question variations. They are not official marking schemes.
- Prepare the final experiment directly. No separate pilot, 20-example approval stage or new source collection is requested. Software checks, validation-based selection and data integrity checks still belong to the work.
- Produce exactly train, validation and test. Prefer four-digit original counts in each where the grouped usable collection supports them. Final counts are not fixed yet.
- Generate lexical and syntactic variations using authored rules and NLP analysis. No generative model is to write the variations. Protect numbers, negation, scope and task requirements.
- Start with Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct. Evaluate full independently generated answers, not answer letters or paraphrases of a supplied answer.
- Plan unchanged-model, original-only QLoRA and original-plus-variations QLoRA arms. Match training exposure as far as practical and disclose token budgets and seeds.
- Keep references and solution reasoning out of evaluation prompts. Keep related questions and all versions together within one split. Do not use test results for design or checkpoint selection.
- A generative LLM judge has not been selected. Implement and substantiate a non-generative reference-based scorer that permits equivalent wording and detects missing or contradictory content. Keyword overlap alone is insufficient.

## Implementation order and outputs

1. Inspect the JSONL, resolve unusable question/answer alignments, pin input hashes, identify related groups and write the final three-split manifest. Keep exclusions traceable.
2. Reuse and extend the deterministic engines for these question stems; retain rule names and edit traces. Freeze the dataset and its variations before final testing.
3. Implement full-response inference with native model templates, fixed decoding, token/truncation records, group-safe resume and output identity checks. The existing A–E MCQ scorer cannot grade paragraphs.
4. Implement reference comparison and document the scoring scale, required-content representation, contradiction handling and limitations. Check its agreement with human assessment as part of final method validation; do not invent official marks or claim that reference similarity proves truth.
5. Implement the two QLoRA training arms, validation-based checkpoint selection and repeated final seeds within a stated compute budget.
6. Provide Windows PowerShell commands and dependency requirements for lab preparation, training, inference, scoring and paired reporting. Run software checks locally where possible. Full GPU execution will be on the separate lab machine unless it is explicitly available to you.
7. Export full answers, per-question scores, original-versus-variation changes, comparisons across training arms, seed results, uncertainty and error analysis. Report positive, negligible or negative results as observed.

Code and dataset preparation are the next work, not completed outputs already present in the repository. Final hyperparameters, split counts, score definitions and number of seeds must be explicitly recorded rather than inferred from an old experiment.

## Useful files

- `PROJECT_FULL_CONTEXT.md`: complete self-contained history and current plan.
- `reports/TEAMMATE_DATASET_AUDIT_20261104.json`: measured structure, counts and file hashes.
- `reports/TEAMMATE_DATASET_AUDIT_20261104.md`: audit findings; its original rejection recommendation is superseded by the owner's decision.
- `rule_benchmark/document_engine.py`, `strong_engine.py`, `engine.py`: existing transformation implementations to assess for reuse.
- `rule_benchmark/lab_inference.py`, `experiment.py`, `run_lab.ps1`: MCQ execution patterns; adapt carefully for response generation and response supervision.
- `rule_benchmark/tests/`: existing regression and integration checks.

The development computer and GPU lab are separate. The last supplied lab specification was Windows PowerShell, NVIDIA RTX A5000 with 24 GB VRAM, and an existing inference environment and Hugging Face cache. Verify actual paths, dependency versions and available models on the machine before execution. Do not assume its drives match your computer or overwrite prior results. No credentials or model weights need to be shared through Git.

## Message the owner can send with the repository

> Read PROJECT_FULL_CONTEXT.md and NEW_TEAMMATE_START.md on codex/rule-based-benchmark. I am also sending the selected exambench_formatted.jsonl; verify its hash in the handoff. Plan and implement the final written-answer robustness experiment using our engineered lexical/syntactic question variations, reference-answer scoring, and matched original-only versus augmented QLoRA comparisons. We have approved using ExamBench despite its synthetic origin. No pilots or replacement dataset collection. Keep exactly three splits and preserve earlier experiments. Document final decisions and provide reproducible lab commands; do not claim GPU results until executed.
