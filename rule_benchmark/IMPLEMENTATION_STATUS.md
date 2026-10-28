# Current combined dataset

The current release is [data/educational-expanded](../data/educational-expanded/README.md):
4,700 training, 1,000 validation and 1,754 test originals. Each has one lexical
and one syntactic rewrite: 7,454 originals, 14,908 rewrites, 22,362 versions.

Training and all previously evaluated records are unchanged. Expansion adds
2,315 evaluation originals and explicitly includes simpler previously excluded
rules. No LLM generation or judge is used. Grammar spot checks led to repairing
choice fronting and rejecting 16 unsupported constructions. This is candidate
material pending independent equivalence review, not a publication-ready seal.

The source bank is hash-locked. Exact duplicate, token-multiset, cross-split
question/version and passage checks run before export. Detailed allocation,
source counts and limitations are in artifacts/combined-20261029/dataset_audit.json.

The previous lab baseline completed for both pinned models on 126 validation and
313 test originals. Those results must be retained. Expanded inference uses a
new data directory and lab-results-expanded, with smoke checks first. Native chat
templates, scoring, precision and metrics are unchanged. New production GPU
results have not yet been obtained. No fine-tuning has run on this dataset.

Full text: scratch/educational-combined-lab-20261029.zip (private lab transfer).
Public IDs, provenance and hashes are published under data/educational-expanded.
