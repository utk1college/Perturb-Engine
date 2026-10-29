# Educational question perturbation experiment

**Evaluating and Improving the Reliability of Large Language Models Under Input Perturbation.**

**Start with the [current project handover](../PROJECT_HANDOFF.md)** for completed
lab results, exact active folders, protected historical work and training gaps.

For the current combined release and exact lab commands, follow the
[expanded release guide](../data/educational-expanded/README.md).
The [Llama/Qwen lab guide](LAB_GUIDE.md) documents the scorer and environment.
It provides setup, native model prompts, resumable runs and automatic metrics.
Public release IDs and hashes are in `data/educational-expanded/`; copy the supplied private
dataset ZIP to the lab before running. Full source text is not published here.

Use exactly three sets:

- Training: 4,700 original questions, for fine-tuning.
- Validation: 1,000 original questions, for choosing training settings.
- Test: 1,754 original questions, for the final before/after comparison.

Each original has one lexical and one syntactic rewrite. Overall: 7,454 originals,
14,908 rewrites and 22,362 versions. Current files are in
`scratch/educational-combined-final-20261029/`. The two former extra roles have been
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

Current additions review table:
`scratch/educational-combined-final-20261029/review_additions.csv`.
Expansion allows the existing simpler lexical and syntactic rules; their counts
and the allocation history are disclosed in the expanded release guide. It does
not establish broader linguistic novelty. Recorded review and sealing are still
required for a claim of independently validated rewrite equivalence.

Compare the unchanged model, original-only fine-tuning and fine-tuning with
originals plus both rewrites. The original-only control repeats each original
three times, matching presentation counts. Use the same scorer, loading precision
and source questions for every arm. Record actual token totals and independent
training seeds. Model prompts retain all four/five choices without truncating
individual versions. The earlier baseline completed; expanded inference is pending and fine-tuning has not started.

Metrics: original/rewrite accuracy, correct-to-wrong flip rate and total changed
answers, with denominators. Summaries by source or subject do not create new
splits. Bootstrap source-question groups with all three versions together.

```powershell
python -m unittest discover -s rule_benchmark/tests -t . -v
```

[Current counts](IMPLEMENTATION_STATUS.md) and [design](DESIGN_PLAN.md).
