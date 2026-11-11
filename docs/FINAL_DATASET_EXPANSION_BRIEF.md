# Brief: expand subject coverage of the final dataset (v2)

Written 2026-11-10 by the planning session for `human-exam-collect`. This brief extends `docs/FINAL_DATASET_BRIEF.md`;
all its rules still apply (§2 hard rules of the first brief, no LLM calls, no text edits, no commits or push, never CBSE).

## 0. Owner approval (2026-11-10, in chat)

Owner: "Let us include them then? why leave something out? if license allows, let us do it then, I am trusting you with licenses. follow latest guidelines!"

That approves, **by name**, every source listed in §2 and §3 below. Anything not listed still needs the owner's OK.
BioASQ is **not** included: it needs the owner to register an account themself. Don't attempt it.

## 1. Tier 1: per-subject caps (no download)

Replace the flat 300 cap with:
- **600**: Computer Science (merged group: `cs`, `cstheory`, `ai`, `datascience`, `scicomp`, `quantumcomputing`, `crypto`,
  `computergraphics`, `networkengineering`, `security`, `cseducators`; keep each item's own `subject` and add `cap_group`)
- **500**: Mathematics (`math`), Physics, Chemistry, Biology (`biology`, `bioinformatics`), Statistics (`stats`), Medicine (MedQuAD, §3)
- **300**: every other cap group
- The cap merges from the first build still apply (`hsm` → History).
- Record the cap table in the datasheet as a design choice: "core subjects weighted higher".

## 2. Tier 2: more sites from the same approved mirror

Use the same mirror `HuggingFaceH4/stack-exchange-preferences` at the **same pinned revision** as the first build, the same `s7` filters
(`CONCEPT`, `BAD_Q`, img/video, the 1,500 candidate cap per site) and the same `finalize.py` Track B filters. Write the new sites to a new
part file and keep the old parts unchanged.

| site folder | subject | subject_area | cap group |
|---|---|---|---|
| stats | Statistics | math | Statistics |
| datascience | Data Science | engineering_cs | Computer Science |
| ai | Artificial Intelligence | engineering_cs | Computer Science |
| crypto | Cryptography | engineering_cs | Computer Science |
| scicomp | Scientific Computing | engineering_cs | Computer Science |
| quantumcomputing | Quantum Computing | engineering_cs | Computer Science |
| computergraphics | Computer Graphics | engineering_cs | Computer Science |
| networkengineering | Computer Networks | engineering_cs | Computer Science |
| security | Information Security | engineering_cs | Computer Science |
| cseducators | CS Education | engineering_cs | Computer Science |
| electronics | Electronics Engineering | engineering | Engineering |
| engineering | Engineering | engineering | Engineering |
| robotics | Robotics | engineering | Engineering |
| materials | Materials Science | science | Engineering |
| dsp | Signal Processing | engineering | Engineering |
| mathoverflow.net | Research Mathematics | math | Research Mathematics |
| health | Health | medicine | Medicine |
| bioinformatics | Bioinformatics | science | Biology |
| space | Space Science | science | Space and Aviation |
| aviation | Aviation | engineering | Space and Aviation |
| quant | Quantitative Finance | commerce | Finance and OR |
| or | Operations Research | math | Finance and OR |
| skeptics | Evidence and Claims | humanities | Skeptics |
| sustainability | Sustainability | science | Earth Science |

Notes:
- **`mathoverflow.net` doesn't match the `[a-z]+\.stackexchange\.com` folder regex.** Extend the regex, set `difficulty = "hard"` with
  `difficulty_basis = "research-level site"`, and print 5 samples so you can confirm that the 50% maths-token rule isn't dropping nearly everything.
- Apply `D_PERSONAL` and `D_TIMELY` to `health` (personal medical situations: `\bmy (doctor|symptoms|son|daughter|mother|father|baby)\b|should i (take|see|go)|i have been`)
  as well as to law, politics and economics. **Never** keep a health item that asks for personal diagnosis or treatment.
- `security` and `electronics` are partly practical how-to sites: print each rule's drops and 5 kept samples for each. If more than 1 in 5 of the kept samples are
  "how do I configure X" tech support, add a regex for `\bhow (do|can) i (configure|install|set up|fix)\b` (log it as `D_HOWTO`) and note it.
- Excluded by design, not licence: the language sites (english, ell, latin and so on: the questions are about wording), religion sites, personal finance,
  workplace, academia (career advice), gaming, hobby sites and tech support (superuser, askubuntu, serverfault, unix, Stack Overflow).
  Put this list and the reason in the datasheet.

## 3. Tier 3: MedQuAD (new source, approved)

- Source: `https://github.com/abachaa/MedQuAD` (`LICENSE.txt` = CC BY 4.0, checked 2026-11-10). Pin the commit SHA, record the
  SHA-256 of every file, and add a `sources.csv` row quoting the licence. Cite Ben Abacha & Demner-Fushman (2019), BMC Bioinformatics.
- Use only folders 1–9. **Skip 10, 11 and 12** (ADAM, MPlusDrugs, MPlusHerbsSupplements): their answers were removed for MedlinePlus copyright.
  Also skip the LiveQA zip.
- Parse the XML deterministically: `Document` (url, source, focus) → `QAPair` (`Question` with `qtype`, `Answer`). Drop any item with an empty answer
  (`D_NOKEY`).
- `track = "reference"` (authoritative institutional answer: NIH/CDC pages), `source = "medquad"`, `key_type = "reference_answer"`,
  `subject = "Medicine"`, `subject_area = "medicine"`, `level = "general_public"`, `difficulty = "medium"` (basis: "source type").
- Filters: answer 50–700 words; drop answers that are mainly lists of links or contact details (`D_LINKS`); drop `D_FIGURE`; drop exact duplicate
  answers (keep one).
- **Grouping:** every QAPair from the same `Document` shares one `group_id`, so a disease never spans dev and test.
- Selection for the 500 cap: stratify by `qtype` × source folder, then rank by answer length nearest 200 words, then id. Everything else goes to a reserve.
- Known weakness, to put in the datasheet: the questions follow templates ("What is (are) X?"), so there's less rewording room. The study reports it per source.

## 4. Rebuild

- Rerun `finalize.py` over everything, with the same seed 42. Decontaminate against ExamBench and run the cross-track check for **all** tracks (0.85 and 0.92).
- Splits: dev 10%, test 90%, stratified by track × cap group, grouped. **Track A keeps its current dev/test assignment** (same ids in the same split).
  New items are split fresh.
- Audit sample: **200 rows** (Track A 50, Stack Exchange 125 stratified by cap group, MedQuAD 25). Keep the existing 150 ids if they're still in test, and add the rest.
- Add a `question_words` field to every record, plus a `length_bin` (`short` < 15, `medium` 15–50, `long` > 50), for the length analysis.

## 5. Documentation (latest practice)

- Update `DATASHEET.md` (Datasheets for Datasets). Add a per-source licence table with attribution requirements: Stack Exchange needs the
  author name, a link to the post and the licence (CC BY-SA 4.0) for every item, and MedQuAD needs the CC BY 4.0 attribution and citation.
- Write `croissant.json`: Croissant 1.0 metadata with the Responsible-AI fields (data collection, biases and limitations, personal or sensitive information,
  intended use), following the NeurIPS Datasets & Benchmarks requirement. Describe the files and fields, but put no item text in it.
- Release plan, unchanged: scripts, ids and URLs only. **TutorEval text is never redistributed.**
- Update `FINAL_REPORT.md` (one screen), `counts_final.json`, `manifest.json` and `collect/README.md`.

## 6. Done when

All of these are true: the outputs exist, a rerun gives identical hashes, no group crosses splits, the Track A split assignment is unchanged, every new site has been
checked by eye (counts per rule and 5 samples), and the MedQuAD folders 10–12 are absent. Then stop and report the new counts table per track and
cap group, and anything uncertain.
