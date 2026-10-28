# Educational question perturbation experiment

**Evaluating and Improving the Reliability of Large Language Models Under Input Perturbation.**

For baseline inference on the lab GPU, follow the [Llama/Qwen lab guide](LAB_GUIDE.md).
It provides setup, native model prompts, resumable runs and automatic metrics.
Public release IDs and hashes are in `data/educational/`; copy the supplied private
dataset ZIP to the lab before running. Full source text is not published here.

Use exactly three sets:

- Training: 4,700 original questions, for fine-tuning.
- Validation: 126 original questions, for choosing training settings.
- Test: 313 original questions, for the final before/after comparison.

Each original has one lexical and one syntactic rewrite. Overall: 5,139 originals,
10,278 rewrites and 15,417 versions. Current files are in
`scratch/educational-dataset-20261028/`. The two former extra roles have been
merged into training/test; they are not separate current evaluation conditions.
Original source identities remain so results can also be inspected by dataset.

The generator uses authored rules with spaCy grammatical analysis and
lemminflect. No generative LLM, LLM judge or similarity/NLI threshold creates or
accepts the rewrites. All versions of a question stay in one split. Duplicate,
protected-literal, option-text and grammatical checks reduce errors but do not
prove equivalence. Candidate acceptance and duplicate decisions are recorded
before final sealing. The v1 candidate collection has been removed.

## Workflow

1. Build or consolidate questions into train/validation/test.
2. Record acceptance of the paired rewrites and resolve duplicate flags.
3. Seal the three files and fix the model, tokenizer and scorer.
4. Fine-tune on training data and use validation for settings.
5. Freeze the final run choice, then compare on the same test questions.

Current review/sealing construction directory:
`scratch/educational-dataset-20261028/construction/`.

```powershell
python -m rule_benchmark.prepare seal --build scratch/educational-dataset-20261028/construction --review REVIEWED.csv --duplicate-decisions DUPLICATE_DECISIONS.jsonl --output SEALED_DIRECTORY
python -m rule_benchmark.experiment initialize --data SEALED_DIRECTORY --work EXPERIMENT_DIRECTORY --model MODEL_REPO --revision MODEL_COMMIT_SHA
```

Compare the unchanged model, original-only fine-tuning and fine-tuning with
originals plus both rewrites. The original-only control repeats each original
three times, matching presentation counts. Use the same scorer, loading precision
and source questions for every arm. Record actual token totals and independent
training seeds. Model prompts retain all four/five choices without truncating
individual versions. No training or test run has been performed yet.

Metrics: original/rewrite accuracy, correct-to-wrong flip rate and total changed
answers, with denominators. Summaries by source or subject do not create new
splits. Bootstrap source-question groups with all three versions together.

```powershell
python -m unittest discover -s rule_benchmark/tests -t . -v
```

[Current counts](IMPLEMENTATION_STATUS.md) and [design](DESIGN_PLAN.md).
