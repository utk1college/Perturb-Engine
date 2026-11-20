# MCQ question set: identifiers and hashes

| Split | Questions |
|---|---:|
| Training | 4,700 |
| Validation | 1,000 |
| Test | 1,754 |

Sources: ARC, OpenBookQA, SciQ, RACE, AQuA, MMLU and AGIEval. Questions were selected from the existing source splits
in a fixed order, never by model scores. Questions that share a reading passage stay in one split. Duplicate checks cover
normalised questions, original and rewrite text, and exact token multisets.

This folder holds only public metadata: `question_ids.json` (question identifiers, source identities and record
hashes) and `release_manifest.json` (split hashes and counts). The question text is not redistributed because the
sources have mixed licence terms; rebuild it from the sources with the pinned identifiers.

The rewrites used in the journal study were rebuilt with `rule_benchmark/build_mcq_final.py` (pooled rules, fixed
priority, two-way meaning checks, plus a null version). Its build manifest and rule priority are in
`rule_benchmark/artifacts/mcq-final-20261119/`.
