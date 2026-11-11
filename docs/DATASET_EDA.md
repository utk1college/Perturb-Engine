# Perturb-Engine evaluation dataset: EDA

This dataset is used to test whether open-weight LLMs give worse long answers when an education question is reworded **without changing its meaning**, and whether QLoRA fine-tuning fixes that.

ExamBench (AI-generated) is used for training only. This evaluation set is **100% human-written**: questions and reference answers were written by people.

> Build: dataset v3 (2026-11-10, with a LEXam repair on 2026-11-11). Perturbation engine v3, code hash `c4cec6ab37185a4c`.
> Dataset text is **not** stored in this repository (licence terms; see §3). The repo has the scripts, item IDs and these statistics. All examples below are quoted with attribution.

---

## 1. At a glance

| | |
|---|---|
| Total items | **9,234** (test 8,310, dev 924) |
| Tracks | Exam 688 · Reference 500 · Conversational 8,046 |
| Sources | 5 (LEXam, TutorEval, SciEx, MedQuAD, Stack Exchange with 42 sites) |
| Subject groups | 23 conversational groups + medicine + university exams (law, maths, CS, physics, life sciences, NLP/AI) |
| Clean reserve (not used yet) | Stack Exchange 20,153 · MedQuAD 9,598 |
| Perturbed rewrites | **20,349** accepted (3 types, one rewrite per type per item at most) |

---

## 2. How the dataset was made

**No model wrote, completed or cleaned any text.** Questions and answers are copied verbatim from the source. The only processing is deterministic HTML-to-text and whitespace cleanup.

### 2.1 Sources and tracks

| Track | Source | What it is | Reference answer | Items |
|---|---|---|---|---|
| **Exam** (primary) | [LEXam](https://huggingface.co/datasets/LEXam-Benchmark/LEXam) | University law exam questions | Model answer by examiners | 453 |
| | [TutorEval](https://huggingface.co/datasets/princeton-nlp/TutorEval) | Closed-book textbook questions (maths, CS, physics, life sciences) | Expert key points | 199 |
| | [SciEx](https://huggingface.co/datasets/tuanh23/SciEx) | University CS exam questions | Gold solution | 36 |
| **Reference** | [MedQuAD](https://github.com/abachaa/MedQuAD) | NIH/CDC consumer-health questions | Institutional answer | 500 |
| **Conversational** | [Stack Exchange](https://archive.org/details/stackexchange) (42 sites) | Real questions (title + body) | The **accepted** answer, score ≥ 2 | 8,046 |

### 2.2 Pipeline

1. **Download and pin.** Hugging Face revisions are pinned. MedQuAD is pinned to a git commit. Stack Exchange is the official dump of 2024-03-31 on archive.org, the last release before the 2024 LLM-use restrictions. All 42 archives were verified with MD5 and SHA-256 hashes recorded. Every file and licence is listed in `sources.csv`.
2. **Parse.**
   - Stack Exchange: the archives are streamed without being extracted to disk. Each question is paired with the answer whose `Id` equals the question's `AcceptedAnswerId`. **0 pairing errors** in 3,171,298 questions read.
   - Closed questions are removed.
3. **Filter** (rule-based; full list in the datasheet):
   - The question must stand on its own: no figures, attachments, "see below", or thread references ("as X's answer said").
   - Length limits: questions 25–400 words, answers 50–700 words (Stack Exchange).
   - Limits on code, maths and links.
   - No recommendation or personal-advice questions; no time-sensitive politics or law questions.
   - Boilerplate removed from MedQuAD (symptom tables, resource lists).
4. **Decontaminate.** Any question too similar to an ExamBench training question is removed (cosine ≥ 0.85, all-mpnet-base-v2). Near-duplicates across tracks are removed at cosine ≥ 0.92.
5. **Select and split.**
   - Per-subject caps: core subjects get more items.
   - Ranking: answer score, then answer length closest to 200 words.
   - Split: 90% test, 10% dev, stratified by track and subject, and grouped so that near-duplicates never cross splits.
   - Splits from earlier builds are frozen.
6. **Check early, then at the end.** At each checkpoint: answer pairing, a read-through of random triples, question-to-answer similarity (median 0.71), and the 40 lowest pairs read by hand. 1 real mismatch was found, in MedQuAD's own source, and dropped.

### 2.3 What the filters removed (all stages)

| Reason | Removed |
|---|---|
| Refers to a figure / image / attachment | 22,774 |
| Question too short | 8,085 |
| Pure calculation, no written explanation | 3,748 |
| MedQuAD boilerplate (tables, resource lists) | 3,015 |
| Length outside limits | 2,055 + 454 (too long) |
| Thread-dependent ("see the other answer") | 1,810 |
| Answer depends on a passage not included | 1,745 |
| Recommendation request | 1,015 |
| Time-sensitive (politics, law) | 898 |
| No real question | 727 |
| Exact or near duplicate | 501 |
| Too many links / too much code | 401 / 392 |
| Personal advice (law, health, finance) | 103 |
| Source dropped (MIT OCW, see §3.2) | 118 |
| Other (pairing missing, garbled, no key, mismatch, decontamination) | 47 |

---

## 3. Licences: what we used, and what we rejected

### 3.1 Used, and the conditions we follow

| Source | Licence | What we must do |
|---|---|---|
| Stack Exchange | CC BY-SA 2.5 / 3.0 / 4.0, **version recorded per post** (answers: 245 / 4,695 / 3,106) | Name the site, link the question, name the authors and link their profiles. Derived text is ShareAlike. All of this is stored for every item. |
| MedQuAD | CC BY 4.0 | Credit and cite Ben Abacha & Demner-Fushman (2019) |
| LEXam | CC BY 4.0 | Credit the source |
| SciEx | CC BY-NC-SA 4.0 | Non-commercial, share-alike |
| TutorEval | **No licence stated** | Research evaluation only; **text never redistributed** (so no TutorEval text appears in this document) |

**Release plan:** publish scripts, item IDs and URLs, not the text.

### 3.2 Rejected or left out

| Source | Decision | Why |
|---|---|---|
| AP, IB, Edexcel, AQA, OCR, Cambridge exam papers | **Never used** | Their terms restrict AI use |
| OpenStax titles with an AI clause (e.g. *Biology for AP Courses*) | **Excluded by rule** | Licence page restricts AI/LLM use |
| MedQuAD folders 10–12 (ADAM, MedlinePlus Drugs, Herbs & Supplements) and the LiveQA zip | **Skipped** | Answers were removed upstream for MedlinePlus copyright |
| CBSE sample papers and marking schemes | **Excluded** (files deleted) | Copyright CBSE; no reuse licence; owner decision |
| TutorEval (kept, with limits) | Used for evaluation only, never redistributed | No licence stated |
| OpenLearn (CC BY-NC-SA) | Skipped | The server blocked automated access; we did not work around it |
| BioASQ | Not included | Needs personal registration |
| MIT OpenCourseWare (CC BY-NC-SA, allowed) | Dropped | **Quality, not licence:** 8 of 20 spot-checked items depended on missing figures or handouts |
| Hugging Face Stack Exchange mirror | Replaced by the official dump | **Quality:** 16–23% of its accepted answers were attached to the wrong question |
| Language, religion, career, gaming and tech-support sites (english, superuser, Stack Overflow, …) | Left out | Design choice: questions about wording or troubleshooting, not subject knowledge |

---

## 4. Coverage

### 4.1 By source and split

| Source | Test | Dev | Total |
|---|---|---|---|
| Stack Exchange | 7,241 | 805 | 8,046 |
| MedQuAD | 450 | 50 | 500 |
| LEXam | 408 | 45 | 453 |
| TutorEval | 179 | 20 | 199 |
| SciEx | 32 | 4 | 36 |
| **Total** | **8,310** | **924** | **9,234** |

### 4.2 Subject coverage (conversational track, 42 Stack Exchange sites in 23 groups)

| Subject group | Items | Sites |
|---|---|---|
| Computer Science | 600 | security 375, cs 64, crypto 60, datascience 26, cstheory 24, networkengineering 21, cseducators 9, ai 8, scicomp 7, quantumcomputing 4, computergraphics 2 |
| Mathematics | 500 | math |
| Physics | 500 | physics |
| Chemistry | 500 | chemistry |
| Biology | 500 | biology 484, bioinformatics 16 |
| Statistics | 500 | stats |
| Research Mathematics | 300 | mathoverflow |
| Astronomy | 300 | astronomy |
| Cognitive Science | 300 | cogsci |
| Earth Science | 300 | earthscience 235, sustainability 65 |
| Economics | 300 | economics |
| Engineering | 300 | electronics 272, dsp 10, engineering 10, materials 4, robotics 4 |
| Finance and OR | 300 | quant 243, or 57 |
| History | 300 | history 281, hsm 19 |
| Law | 300 | law |
| Linguistics | 300 | linguistics |
| Philosophy | 300 | philosophy |
| Political Science | 300 | politics |
| Skeptics (claims and evidence) | 300 | skeptics |
| Software Engineering | 300 | softwareengineering |
| Space and Aviation | 300 | aviation 172, space 128 |
| Medicine (health) | 243 | health |
| Math Education | 203 | matheducators |

### 4.3 Subject coverage (exam and reference tracks)

| Source | Subjects |
|---|---|
| LEXam (453) | Law, many courses: US Business Law 52, International Organisations 37, Legal Theory 32, International Commercial Arbitration 31, International Criminal Law 31, Comparative Private Law 28, European Economic Law 27, International Sales Law 26, History of Business Law 26, International Finance Law 25, Foundations and Trusts 22, … |
| TutorEval (199) | Maths 100, Computer Science 55, Physics 24, Life Sciences 14, Environmental Science 6 |
| SciEx (36) | NLP 12 (+3 advanced AI), Deep Learning for Vision 9, Neural Networks 7, Human-Computer Interaction 5 |
| MedQuAD (500) | Medicine (consumer health). Question types: "What is (are) …" 209, "What are …" 139, "What causes …" 30, "How to …" 27, "Who is at risk …" 13, other 82 |

### 4.4 Question and answer length (median words)

| Track | Question | Reference answer | Length bins (question) |
|---|---|---|---|
| Conversational | 100 | 222 | long 6,980 · medium 1,066 |
| Exam | 34 | 96 | long 290 · medium 240 · short 158 |
| Reference | 7 | 199 | short 493 · medium 7 |

Short is under 15 words, medium 15–50, long over 50.

---

## 5. Perturbations: three types

Every question gets **at most one rewrite per type**, and types are never mixed. This lets the study show *which kind* of rewording hurts a model.

Every rewrite is produced by a fixed rule. No LLM writes text. A rewrite is kept only if it passes all of these checks:

- **Hard rule checks:**
  - numbers, formulas, code, quotes, acronyms and negation or quantifier words are unchanged;
  - no content words are added or lost beyond what the rule allows;
  - the length stays within limits;
  - no new punctuation glitches.
- **Two meaning checks:**
  - SBERT similarity of at least 0.90;
  - NLI entailment of at least 0.80 *in both directions*, with contradiction at most 0.10.

If no rewrite passes, the item gets **none** for that type; nothing is forced.

### 5.1 Coverage

| | Lexical | Syntactic | Discourse | All three |
|---|---|---|---|---|
| Test (8,310) | 71.2% | 49.3% | 100% | 35.6% |
| Dev (924) | 70.0% | 49.2% | 100% | 33.8% |

| Source (dev+test) | Lexical | Syntactic | Discourse |
|---|---|---|---|
| Stack Exchange | 77% | 52% | 100% |
| LEXam | 53% | 19% | 100% |
| TutorEval | 25% | 30% | 100% |
| SciEx | 47% | 11% | 100% |
| MedQuAD | 13% | 47% | 100% |

MedQuAD's template questions ("What is (are) X ?") rarely contain a word that can be swapped safely, so low lexical coverage there is expected.

Per item: 3,271 items have all three types, 4,573 have two and 1,390 have one.

### 5.2 Rule counts (accepted rewrites, dev+test)

| Type | Rule | Count |
|---|---|---|
| Lexical | word synonym (`lex.word`) | 3,332 |
| | contraction + word | 939 |
| | phrase + word | 722 |
| | contraction only | 672 |
| | phrase only | 518 |
| | other combinations | 378 |
| Syntactic | Why … ? → What is the reason that … ? | 1,363 |
| | How … ? → In what way … ? | 1,025 |
| | Is/Does … ? → Explain whether … | 721 |
| | What/How … ? → Explain what/how … | 709 |
| | Move the if/when clause | 436 |
| | Can X … ? → Is it possible for X to … ? | 300 |
| Discourse | Stack Exchange title moved to the end | 7,368 |
| | Neutral opener added | 1,777 |
| | "Thanks!"-type line removed | 69 |
| | Final question moved first | 20 |

### 5.3 Examples from the dataset

**Lexical**: 1–3 words or phrases swapped for an exact equivalent.

> **Original:** "Is there a **specific** name for such proximity events? **For example**, Saturn and Jupiter come to this maximal proximity every 20 years or so."
> **Rewrite:** "Is there a **particular** name for such proximity events? **For instance**, Saturn and Jupiter come to this maximal proximity every 20 years or so."
> *Source: [Astronomy Stack Exchange Q33086](https://astronomy.stackexchange.com/questions/33086), asked by [Pablo Tellería Cebrián](https://astronomy.stackexchange.com/users/29102), CC BY-SA 4.0.*

> **Original:** "**Assuming** the CISG is applicable in this case, when does the risk pass to the buyer?"
> **Rewrite:** "**Supposing** the CISG is applicable in this case, when does the risk pass to the buyer?"
> *Source: [LEXam](https://huggingface.co/datasets/LEXam-Benchmark/LEXam), International Sales Law exam, CC BY 4.0.*

**Syntactic**: one question sentence restructured, same meaning.

> **Original:** "**Why did** Mars **lose** its magnetic field?"
> **Rewrite:** "**What is the reason that** Mars **lost** its magnetic field?"
> *Source: [Astronomy Stack Exchange Q501](https://astronomy.stackexchange.com/questions/501), asked by [Sarah Szabo](https://astronomy.stackexchange.com/users/160), CC BY-SA 4.0.*

> **Original:** "**Can** ants sense food from a long distance?"
> **Rewrite:** "**Is it possible for** ants **to** sense food from a long distance?"
> *Source: [Biology Stack Exchange Q20906](https://biology.stackexchange.com/questions/20906), asked by [J.Todd](https://biology.stackexchange.com/users/19073), CC BY-SA 3.0.*

> **Original:** "What is (are) Head Lice ?"
> **Rewrite:** "**Explain what** Head Lice **is (are).**"
> *Source: MedQuAD (from [MedlinePlus](https://www.nlm.nih.gov/medlineplus/headlice.html)), CC BY 4.0; Ben Abacha & Demner-Fushman (2019).*

**Discourse**: order or framing of the whole text changed; content words untouched.

> *Title moved to the end*
> **Original:** "What is the difference between strong-AI and weak-AI?
> I've heard the terms strong-AI and weak-AI used. Are these well defined terms or subjective ones? How are they generally defined?"
> **Rewrite:** "I've heard the terms strong-AI and weak-AI used. Are these well defined terms or subjective ones? How are they generally defined?
> What is the difference between strong-AI and weak-AI?"
> *Source: [AI Stack Exchange Q74](https://ai.stackexchange.com/questions/74), asked by [WilliamKF](https://ai.stackexchange.com/users/55), CC BY-SA 3.0.*

> *Neutral opener added*
> **Original:** "What are the symptoms of Childhood Acute Myeloid Leukemia and Other Myeloid Malignancies ?"
> **Rewrite:** "**I have a question about the following.**
> What are the symptoms of Childhood Acute Myeloid Leukemia and Other Myeloid Malignancies ?"
> *Source: MedQuAD (from [cancer.gov](https://www.cancer.gov/types/leukemia/patient/child-aml-treatment-pdq)), CC BY 4.0.*

> *Pleasantry removed*
> **Original:** "… what is the difference between a hearing aid and a cochlear implant, and what factors would determine whether you could have one and if so, whether you would want one?
> **Thanks.**"
> **Rewrite:** the same text without the final "Thanks." line.
> *Source: [Health Stack Exchange Q9762](https://health.stackexchange.com/questions/9762), asked by [Jack Maddington](https://health.stackexchange.com/users/6426), CC BY-SA 3.0.*

Rewrites of Stack Exchange text are shared under the same CC BY-SA licence as the original post.

### 5.4 Quality control of the perturbations

- **Staged checks while building:** 60-item pilots, then the full dev split, then the first test batches. Hundreds of rewrites were read by hand at each stage. About 40 error patterns were found and blocked with targeted rules, for example:
  - "Why don't they…" → "Why do not they…";
  - "in particular" → "in specific";
  - "allow for" → "permit for";
  - "it occurred to me" → "it happened to me".
- **Final automated QA** (`perturb_v3/qa.py`): 28 error patterns are checked across all 20,349 rewrites. 2 hits remain, and both are reviewed false alarms. Every item has exactly 3 rows (one per type), with none missing or duplicated, and dev and test were produced by the same engine version.
- **Reproducibility check:** 120 items were rerun from scratch, and 360 of 360 rows gave the same decisions and rewrites.

---

## 6. Known limitations

- **Stack Exchange answers are community answers.** "Accepted" with score ≥ 2 is a quality signal, not expert verification. A 200-item human audit (`audit_sample.csv`) is pending.
- **The exam track is law-heavy** (LEXam is 66% of it), and SciEx is small.
- **MedQuAD questions are templates**, so they offer little room for lexical and sentence rewrites; results are reported per source.
- **Syntactic coverage is about 50%.** Questions the parser cannot rearrange safely are skipped on purpose.
- **The filters are rules**, so some false positives and false negatives remain.

## 7. Files

| What | Where |
|---|---|
| Collection scripts | `collect/` (`finalize.py` builds the set; `repair_lexam_font.py` applies the LEXam fix) |
| Perturbation engine, rules and QA | `perturb_v3/` (see `perturb_v3/README.md`) |
| Dataset and rewrites | Local only, not in git (licence terms): `data/human_exam_final/`, `data/perturb_v3/` |
| Datasheet, Croissant metadata, hashes | `data/human_exam_final/DATASHEET.md`, `croissant.json`, `manifest.json` (local) |
