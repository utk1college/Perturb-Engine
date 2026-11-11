# Rerun (from repo root; use .venv-collect, always `python -I`)
1. `s1_s3_hf.py` (LEXam, TutorEval), `s2_sciex.py` (needs HF login with SciEx access)
2. `s5_ocw_index.py exams` and `... assignments`; `s5_ocw_fetch.py exams|assignments`; `s5_ocw_parse.py`
3. `s7_stackexchange.py` (HF mirror shards only)
4. `build.py` (merge, dedupe, group, counts, manifest; embedding cache in data/human_exam/emb_cache.npz), `postfix.py`, `checks.py`, `spot_render.py`
Excluded: CBSE (owner decision), OpenLearn (`s6_openlearn.py`, blocked by server). Raw data are git-ignored.

## Final dataset (docs/FINAL_DATASET_BRIEF.md)
Run from repo root after `build.py`/`postfix.py`: `.venv-collect\Scripts\python.exe -I collect\finalize.py`
Reads `data/human_exam/items.jsonl`, `emb_cache.npz` and the ExamBench items file (path constant `EXB` at the top of the script, read only; embeds locally, no network).
Writes `data/human_exam_final/` (git-ignored): eval_test/eval_dev/se_reserve/dropped_final .jsonl, counts_final.json, audit_sample.csv, AUDIT_HOWTO.md, DATASHEET.md, FINAL_REPORT.md, diagnostics.txt, manifest.json.
Deterministic (seed 42): two runs give identical hashes in manifest.json. `NOTES_manual.md` in that folder is a hand-written note that the script appends to the datasheet and report; keep it there.

## Expansion (docs/FINAL_DATASET_EXPANSION_BRIEF.md)
1. `s7b_stackexchange_more.py`: 24 more Stack Exchange sites from the same mirror at the pinned revision (writes parts/stackexchange2*.jsonl; old parts untouched).
2. MedQuAD: `git clone --filter=blob:none --no-checkout --depth 1 https://github.com/abachaa/MedQuAD data/human_exam_raw/medquad/repo`, then `git sparse-checkout set 1_CancerGov_QA 2_GARD_QA 3_GHR_QA 4_MPlus_Health_Topics_QA 5_NIDDK_QA 6_NINDS_QA 7_SeniorHealth_QA 8_NHLBI_QA_XML 9_CDC_QA` and `git checkout` (folders 10-12 are never fetched). Then `s8_medquad.py`.
3. `finalize.py` (as above). It also needs `collect/pinned_split_v1.json` and `collect/pinned_audit_v1.json` (the v1 dev/test assignment and the 150 v1 audit ids; do not regenerate them). Writes croissant.json too. Embedding cache: data/human_exam_raw/finalize_cache.npz.

## v3: Stack Exchange from the official dump (docs/SE_OFFICIAL_DUMP_BRIEF.md)
Rerun order: `s9_se_download.py` (42 archives from archive.org, MD5 checked against collect/se_dump_files.json), `s9b_se_parse.py parse` (stream Posts.xml/Users.xml through 7-Zip, no extraction), `s9b_se_parse.py build`, `s8_medquad.py`, then `finalize.py` (twice to confirm identical hashes).
Pinned inputs (never regenerate): collect/pinned_split_v1.json, pinned_split_v2.json, pinned_split_v21.json (earlier dev/test assignments), pinned_audit_v2.json, collect/mismatch_decisions.json (hand-reviewed `D_MISMATCH`). collect/mismatch_decisions_v2.1_hfmirror.json is the archived list for the old mirror. The Hugging Face mirror files stay in data/human_exam_raw/s7 for provenance only; nothing from them is used. collect/checkpoints.py reproduces CP1.
