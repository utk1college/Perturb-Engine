# rule_benchmark: MCQ rewrite engine and dataset builders

Rule-based rewrites for multiple-choice questions. Only the question stem changes; options, answer key and passage are
never touched. No LLM writes or edits any text.

| File | What |
|---|---|
| `engine.py` | MCQ rewrite rules (lexical and syntactic families), with spaCy `en_core_web_sm` |
| `sources.py`, `extended_sources.py` | Pin and normalise the source datasets (ARC, OpenBookQA, SciQ, RACE, AQuA, MMLU, AGIEval) |
| `build.py`, `filter_candidate_splits.py`, `expand_evaluation.py`, `consolidate.py`, `prepare.py`, `lab_dataset.py` | Split before rewriting, export rewrite attempts with provenance, assemble the 4,700 / 1,000 / 1,754 question set, and package text privately with public ids and hashes |
| `build_mcq_final.py` | **Final rewrites used in the journal study.** Pools the rules of this engine and `perturb_v3`, tries them in a fixed priority (`artifacts/mcq-final-20261119/PRIORITY.md`), keeps the first candidate that passes the `perturb_v3` hard checks and two-way NLI checks, and adds a null version (one doubled space, position chosen by a hash of the id) |
| `lab_inference.py`, `experiment.py`, `metrics.py`, `run_lab.ps1`, `setup_lab.ps1` | Earlier letter-scoring baseline pipeline (the journal experiments use `mcq_lab/`) |
| `artifacts/` | Build manifests, audits and verification records (no question text) |
| `tests/` | Unit tests |

## Final MCQ rewrites

Needs the engine environment from `SETUP.md` (both spaCy models and the two meaning-check models). The input question
set (`scratch/educational-combined-final-20261029/`) is rebuilt locally from the sources; it is not in the repository.

```powershell
python -I rule_benchmark/build_mcq_final.py explore-train --n 600   # rule frequencies on training questions only
python -I rule_benchmark/build_mcq_final.py pilot --n 200            # first 200 validation questions, writes PILOT.md
python -I rule_benchmark/build_mcq_final.py build                    # all splits, then integrity checks and manifest
```

The build is resumable and deterministic; `artifacts/mcq-final-20261119/manifest.json` records the coverage per split
and axis, the rule distribution, thresholds, model revisions and file hashes of the build used in the paper.

## Tests

```powershell
python -m unittest discover -s rule_benchmark/tests -t . -v
```
