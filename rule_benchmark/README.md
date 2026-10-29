# Educational perturbation experiments

The next task is to collect educational questions with written answers and
marking schemes. One person will do the collection. Use the self-contained
[dataset collection task](../DATASET_COLLECTION_TASK.md). The
[source audit](../reports/open_ended_selection_20261029/AUDIT.md) explains the
source choices and restrictions. No written-answer dataset or validated grader
has been built yet. Fine-tuning is paused.

## Completed MCQ baseline

The latest [document dataset](../data/educational-document-20261029/README.md)
has 2,096 train, 1,002 validation and 1,000 test originals. Every original has
one lexical and one syntactic rewrite. Generation uses authored rules, spaCy
and lemminflect. Passage-based items rewrite the passage; these are not all
question-only perturbations. Automatic integrity checks do not certify meaning
preservation for every item.

The owner completed Llama and Qwen validation/test inference on the lab system.
On the 1,000-question test, Llama scored 75.30% on originals and 75.45% across
rewrites; Qwen scored 87.10% and 86.85%. These results show little overall change
for this dataset. They do not establish robustness to all paraphrases or support
a claim that fine-tuning improved robustness. Detailed owner-supplied figures
are in [reported_lab_results.csv](../data/educational-document-20261029/reported_lab_results.csv).
Raw predictions remain on the lab system; the figures were not recomputed here.

## Code and reproduction

- `document_engine.py`, `document_dataset.py` and `document_audit.py`: document
  rewrite generation, three-split assembly and integrity checks.
- `experiment.py`, `run_lab.ps1` and [LAB_GUIDE.md](LAB_GUIDE.md): MCQ inference
  and metrics. This scorer chooses answer letters; paragraph answers need a new scorer.
- `strong_*.py`, `run_strong.ps1` and [STRONG_EXECUTION.md](STRONG_EXECUTION.md):
  superseded question-only attempt, retained to explain its outcome.
- [Document dataset guide](../data/educational-document-20261029/README.md):
  source locks, build commands, private bundle installation and audit limits.
- [Project handover](../PROJECT_HANDOFF.md): earlier experiment history.
  Its older 4,700/1,000/1,754 counts describe the previous collection.

Full question text, source downloads, model weights and local lab outputs stay
outside Git. Public release metadata and source audit records remain versioned.
Use the private lab bundle to reproduce the completed baseline.

Run the implementation checks from the repository root:

```powershell
python -m unittest discover -s rule_benchmark/tests -t . -v
```
