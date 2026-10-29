# Full execution result — 29 October 2026

The proposed strong engine failed to produce a usable benchmark.

| Stage | Result |
|---|---|
| Tests | 57 run, one skipped, no failures |
| Educational source pool | 335,174 questions |
| Full generation attempts | 286,052 |
| Generation exceptions | 0 |
| Groups after variant collision exclusion | 286,050 |
| Complete strong original/lexical/syntactic groups | 20 train, 0 validation, 0 test |
| Primary source mix | 19 AQuA mathematics, 1 RACE |
| Review export | 40 selected rewrite rows, unapproved |
| Seal/package | Not created: no held-out cohort and no recorded equivalence review |
| Model inference | Not run; separate lab inaccessible from this computer |

Code SHA identity: `9145065671c17ae1abd15dc88d5fad537dcf2bb94300007de145051814b459da`.
Build manifest SHA256:
`543e546c560c0b0ca93016be855e551f10fd681edc9cd03b0c4bbef4f7ec1674`.

MedMCQA revision: `91c6572c454088bf71b679ad90aa8dffcd0d5868`.
MMLU revision: `c30699e8356da336a370243923dbaf21066bb9fe`.
Source-file hashes and exclusion manifests are retained locally.

Full outputs: `scratch/strong-20261029-v2-full/`.
Execution summary: `scratch/strong-20261029-v2-execution.json`.
Matching source snapshot: `scratch/strong-20261029-v2-code/`.
Review: `scratch/strong-20261029-v2-selected-review.csv`.
Tests: `scratch/strong-final-test-results.txt`.

Execution fixes added parse caching and deterministic multiprocessing; the
parallel build/review/seal/export path passed a synthetic integration test.
These improve execution speed, not rule applicability. The original expanded
dataset, private ZIP and baseline were not overwritten.

The failure is the intersection of strong-family eligibility: the primary
collection requires both a composed lexical rewrite and a structural syntactic
rewrite of the same original. Pool size did not solve that limitation. Separate
single-family candidates and reference rewrites are retained in groups.jsonl;
they are not equivalent to complete primary pairs. A new engine design requires
training-only development, another immutable build, and actual review. Do not
manufacture held-out splits from these 20 records, promote mild rules, or claim
strong perturbation efficacy from this run.
