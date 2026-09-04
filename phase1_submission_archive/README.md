# Phase 1 Submission Archive

This directory is a frozen copy of the Phase 1 project state. It exists to
preserve the work submitted to the conference without moving or changing any
live project file.

## Archive boundary

- **Repository snapshot:** `repository/` is a byte-for-byte Git archive of
  commit `b285b943a17d3ac1fba0736dfaaed3fea540d891`.
- **Commit timestamp:** 2026-07-21 16:25:55 +05:30.
- **Why this commit:** it is the latest commit on `main` before the 2026-08-15
  submission deadline.
- **Submitted paper:** `paper/Hita_2026_2.pdf`.
- **Paper SHA-256:**
  `9AFE4F5656EF2FFB1FB0FD7E37D507BBBA241DADE17582E9092553BE0CDFC0E4`.

The snapshot contains the Phase 1 benchmark builder, perturbation engines,
V2 test suite, raw inference outputs, metrics, figures, statistical-validation
script, and Phase 1 reports as they existed in that commit.

## Do not move the live Phase 1 paths

The active Phase 2 code still reads `benchmark/data/test_suite_v2.json` and
reuses shared modules in `benchmark/` and `src/`. Those live paths remain in
place deliberately. This directory is a preservation copy, not a replacement
for them.

## Important limits

This archive preserves tracked repository content and the submitted PDF. It
does not include external base-model weights, the Hugging Face MMLU source
revision/cache, or lab-machine credentials. The committed benchmark JSON and
raw inference results are included, so the submitted tables can be audited
without regenerating the benchmark.

## Integrity check

To independently recreate the repository part of this archive from Git:

```powershell
git archive --format=tar b285b943a17d3ac1fba0736dfaaed3fea540d891
```

Do not edit files under this directory. Make new work only in the live project
paths outside `phase1_submission_archive/`.
