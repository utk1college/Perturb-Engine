# Current educational dataset

28 October 2026. The previous v1 candidates and reports have been removed from the current checkout. The earlier 528-group capped pilot is superseded; it is not the current dataset.

**5,139 original question groups + 10,278 rewrites = 15,417 total versions.**

| Split | Originals | Rewrites | Total versions |
|---|---:|---:|---:|
| train | 4,125 | 8,250 | 12,375 |
| validation | 126 | 252 | 378 |
| test | 210 | 420 | 630 |
| transfer | 103 | 206 | 309 |
| rule_development | 575 | 1,150 | 1,725 |

This is 9.7 times the number of originals in the capped pilot. There is no source/role size cap. Every exported record has exactly one lexical and one syntactic rewrite; incomplete groups are excluded and counted in coverage.

## Files

- `scratch/educational-dataset-20261028/{train,validation,test,transfer,rule_development}.jsonl`: the current complete question groups, with exactly two texts in `variants`.
- `scratch/educational-dataset-20261028/review.csv`: the corresponding selected rewrites and provenance.
- `scratch/educational-dataset-20261028/manifest.json`: counts and file hashes.
- `scratch/rules-expanded-20261028-final/`: uncapped source attempts, rejected/incomplete cases, shallow controls and coverage audits.
- `rule_benchmark/artifacts/expanded-20261028/`: small source, build and dataset records for GitHub.

## What changed

- Removed the 100/source/role pilot cap.
- Added grammar-checked count/amount and percentage paraphrases, reading main-idea/author-purpose substitutions, and copular embedding.
- Added existential inversion and refused malformed percentage/source constructions after development inspection.
- Removed old v1 full/smoke candidate builds, owner-approval exports and v1 reports. Original benchmark sources and completed model experiments are separate and remain intact.
- 42 tests pass, including CPU LoRA train/save/reload, five-option scoring, exactly-three-version checks and new grammar regression cases.

## Sources

| Source | Selected original groups |
|---|---:|
| allenai/ai2_arc | 155 |
| allenai/openbookqa | 33 |
| allenai/sciq | 459 |
| cais/mmlu | 95 |
| ehovy/race | 1,493 |
| google-deepmind/AQuA | 2,896 |
| ruixiangcui/AGIEval | 8 |

The normalized source pool contains 237,246 questions from ARC, OpenBookQA, SciQ, RACE, MMLU, AQuA and eligible English AGIEval subsets. Pool size is not dataset size. MedQA is deferred pending source/split verification.

## Status and limits

The current files are automatically screened candidates, not an independent item-by-item review or final dataset seal. They have zero unexpected generation errors and no exact cross-role text collisions in the selected collection. Flagged possible duplicates still need resolution. No generative LLM creates or judges them. No new full-model evaluation or GPU fine-tuning has run.

The syntax distribution still favors question embedding; broader grammatical generalization is not established by the size increase. Source and rule counts are disclosed in the dataset manifest. Do not pool changed-meaning controls with the main flip metric. Record acceptance and duplicate decisions before sealing and GPU execution. Raw exam text remains local pending source redistribution checks.
