# Educational perturbation dataset

5,139 original question groups, each with lexical and syntactic variants.
Training: 4,700; validation: 126; test: 313. No extra experimental splits.

`question_ids.json` provides source identities, experimental split and record
hashes. `release_manifest.json` provides exact split-file hashes and counts.
Full question text is supplied in the private lab ZIP, not this public directory.

The collection combines ARC, OpenBookQA, SciQ, RACE, AQuA, MMLU and AGIEval
materials. Their terms differ; in particular the RACE card specifies
non-commercial research and identifies third-party passages. A source repository's
software license alone does not establish redistribution permission for all exam
passages. We have not assumed a blanket license for this combined text release.

Sources:
- https://huggingface.co/datasets/allenai/ai2_arc
- https://huggingface.co/datasets/allenai/openbookqa
- https://huggingface.co/datasets/allenai/sciq
- https://huggingface.co/datasets/ehovy/race
- https://huggingface.co/datasets/cais/mmlu
- https://github.com/google-deepmind/AQuA
- https://github.com/ruixiangcui/AGIEval

The text is automatically screened, rule-generated candidate material. It is
not claimed to have independent expert verification of every rewrite. Keep that
limitation with the results. The original source identity and reference answer
are retained; no generative model created these rewrites.

Install the supplied ZIP using `rule_benchmark.lab_dataset unpack`, or use
`rule_benchmark/run_lab.ps1`. See [the lab guide](../../rule_benchmark/LAB_GUIDE.md).
