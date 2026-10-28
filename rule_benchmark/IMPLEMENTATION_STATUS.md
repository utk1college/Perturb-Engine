# Current dataset and experiment

Only three experimental splits are used.

| Split | Original questions | Rewrites | Total versions |
|---|---:|---:|---:|
| Training | 4,700 | 9,400 | 14,100 |
| Validation | 126 | 252 | 378 |
| Test | 313 | 626 | 939 |
| Total | 5,139 | 10,278 | 15,417 |

The former rule-development questions were merged into training; the former
transfer questions were merged into test. Question text, rewrites, options,
reference answers and group identities were unchanged. Original benchmark source
and official split metadata remain for provenance, not extra experimental sets.
No new generation, model evaluation or training was performed for consolidation.

Current data: `scratch/educational-dataset-20261028/{train,validation,test}.jsonl`.
The same directory contains `review.csv`, `manifest.json` and a derived
`construction/` record compatible with review/sealing. Superseded five-role
construction logs are historical inputs, not active dataset splits.

Every group has exactly original + lexical + syntactic. The data remain
candidates pending recorded acceptance and duplicate resolution. No independent
review or GPU efficacy results are claimed. Existing 42 tests cover the pipeline;
the consolidation itself checked all question-content fingerprints and exact
cross-split text and passage overlap. The full dataset count is unchanged.
