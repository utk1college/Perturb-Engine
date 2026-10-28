# Combined educational dataset — 29 October 2026

| Split | Originals | Rewrites | Total versions |
|---|---:|---:|---:|
| Training | 4,700 | 9,400 | 14,100 |
| Validation | 1,000 | 2,000 | 3,000 |
| Test | 1,754 | 3,508 | 5,262 |
| Total | 7,454 | 14,908 | 22,362 |

This single combined release contains every previous record in its previous
experimental split, plus 2,315 new unique evaluation questions. Training is
byte-identical. No LLM generated or judged questions or rewrites.

Expansion includes simpler existing rules: answer-list lexical substitution and
choice-phrase reordering. They were previously classed as shallow controls; this
release explicitly includes them, without claiming new substantive linguistic
coverage. Of 2,315 additions, 2,269 use lexical.following and 2,267 use
syntactic.choice_fronting. The fronting rule was repaired to leave predicate
adverbs in place; 16 unsupported source constructions were excluded. Old evaluated
records were preserved. Independent expert rewrite review is still pending.

Source provenance remains ARC, OpenBookQA, SciQ, RACE, AQuA, MMLU and AGIEval.
Selection uses existing source questions and fixed order, never model scores.
615 new source-test questions were allocated to validation before inference to
reach 1,000 validation originals; none entered training. Existing experimental
assignments and source split metadata are preserved. Shared passages stay in one
experimental split. Duplicate checks cover normalized questions, original and
rewrite text, and exact token multisets for additions; complete semantic
uniqueness is not proven. Different questions sharing a passage are valid groups.
The expanded evaluation follows inspection of earlier test results; report that
history and do not present it as an untouched confirmatory test.

The public files contain IDs/provenance and hashes. Source text remains in the
private educational-combined-lab-20261029.zip due to mixed source terms. See the
original release source links in ../educational/README.md.

## Lab commands (PowerShell)

Copy the new ZIP to E:\educational-combined-lab-20261029.zip. From
E:\perturb-inference run:

```powershell
git pull --ff-only origin codex/rule-based-benchmark
powershell -NoProfile -ExecutionPolicy Bypass -File .\rule_benchmark\run_lab.ps1 -DatasetZip E:\educational-combined-lab-20261029.zip -CacheRoot E:\hf-cache -DataDirectory data/educational-expanded -WorkDirectory lab-results-expanded -SmokeOnly
```

After both smoke checks pass, repeat without -SmokeOnly. The runner evaluates
1,000 validation plus 1,754 test originals with three views: 8,262 presentations
per model, 16,524 for both. It uses both existing cached models sequentially.
Final eligibility is checked with both actual tokenizers without truncation.
Original baseline files remain in lab-results; expanded results are separate:

```powershell
Import-Csv .\lab-results-expanded\summary.csv | Format-List
```

Do not resume the old work directory with new data/code. Fine-tuning later uses
the same 4,700 training groups and this combined release for evaluation. Maintain
original-only versus augmented controls; validation chooses settings.
