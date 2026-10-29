# Source selection audit for the educational robustness project

29 October 2026. This supersedes the recommendations in the earlier research inventory. It selects sources and defines collection work; it does not create or certify a new dataset.

## Decision

**Preferred main corpus: selected CBSE Class XII constructed-response questions with official marking schemes, conditional on clearing the intended reuse.** Start with Business Studies, Economics, Biology and Chemistry. Extend to History and Political Science after the first collection review. These are official assessment archives, not a pre-existing standardized LLM benchmark; the resulting collection must be described as a new curated benchmark.

**Existing benchmark anchors: SciEx for a small CS pilot, and English LEXam for a limited legal-reasoning challenge.** SciEx is conditional on authorized gated access and item screening. LEXam has an explicit CC-BY-4.0 dataset license, but only 516 English questions before filtering. Do not let this convenient law subset dominate the educational corpus.

**Exclude AP materials from the planned collection.** The current College Board permissions page explicitly excludes generative-AI use and AI training. Publicly downloadable papers are not an authorization for this project. My previous recommendation of AP as a practical source was premature.

No audited ready-made source simultaneously supplies thousands of English, self-contained, substantial question stems, paragraph answers, complete human-authored rubrics and clearly reusable training material. In particular, a four-digit count in each final split is not currently established. Quality and documented rights take precedence over padding counts.

## What was actually audited

- Full structural/length census of pinned LEXam open-question files: 2,841 records.
- Full structural/length census of SQuALITY v1.3: 635 questions, 127 stories and 2,540 references.
- Official QASPER v0.3: 5,049 questions and their answer annotations.
- Downloaded ExpertQA LFQA domain and random releases: 2,169 records per arrangement. These are alternative arrangements of a corpus, not two additive question banks; the published headline is 2,177.
- Downloaded 14 CBSE PDFs across seven subjects and 14 AP PDFs across four subjects. Six CBSE pairs and all AP files underwent text extraction; the corrected Political Science pair was checked through the official web PDF representation. Three representative marking pages were rendered and visually inspected.
- A seeded sample of 20 English LEXam question/reference pairs was manually inspected for suitability. This was a suitability screen, not legal-expert validation.
- SciEx paper, public example and dataset access conditions were inspected. Its gated item files were NOT accessed; exact English/text-only/free-response/reference intersections remain unknown.
- Source policies, dataset licenses, original grouping and annotation provenance were checked where available. This is not a legal determination or an exhaustive semantic review of every item.

Machine evidence: `record_profiles.json`, `download_manifest.json`, `qasper_downloads.json`, `document_manifest.json` and `pdf_structure.json`. Full downloaded raw material remains in the ignored local audit cache `scratch/openended-audit-20261029/`; it is not part of a publishable release.

Word counts below use whitespace splitting. The 40-word question and 80-word answer bins are descriptive diagnostics, NOT automatic acceptance thresholds. Reference length alone neither proves answer quality nor determines the expected generated answer length.

## Ranked disposition

| Source | Measured suitability and limits | Decision |
|---|---|---|
| CBSE constructed responses | Official question/marking pairs. Business Studies has lengthy application scenarios; Economics specifies 60–80, 80–100 and 100–150-word response bands in the inspected paper. Marking instructions include alternatives, partial marks and any-k-of-n rules. Some questions depend on diagrams or prescribed passages. Eligible corpus size has not been counted. | Preferred main source, conditional on intended-use clearance; select explanation/application questions individually. |
| SciEx | 154 unique questions overall; paper reports 95 English entries, 121 text-only items and 120 items with references, but these are overlapping sets. Formats include tasks unsuitable for paragraph QA. Public example 4-2 tests dense retrieval representations and negative training pairs. | Small technical pilot/anchor after access and item review. Not a bulk source. |
| LEXam open_question | 516 English records: 80 original dev, 436 original test. Median stem 75 words; median answer 163. There are 253 records meeting BOTH diagnostic bins (question >=40, answer >=80) before content screening. Some references are extremely terse or refer to earlier subquestions. Legal expertise and exam-date jurisdiction matter. | Limited challenge subset; use intact case scenarios and complete references. Prefer holding its eligible material out of fine-tuning. |
| SQuALITY v1.3 | Median question 8 words, maximum 27; median first reference 204 words; median story 5,032 words. All 635 questions have four references; 127 use the same plot-summary prompt. CC-BY-4.0 data license. | Reserve for a separate long-context study, not the main long-question exam corpus. Repeating the earlier passage-heavy design would not address the stated selection goal. |
| QASPER | Of 5,049 questions, 1,569 have at least one free-form reference; only 11 have a free-form reference of >=80 words. Among free-form items, median question 8 words and median longest free-form reference 13 words. | Exclude from the primary paragraph-answer corpus. Evidence selection is useful but it is not a large bank of long answers. |
| ExpertQA LFQA release | Downloaded domain arrangement: 2,169 records, median question 15 words, median answer 126; 153 meet both diagnostic bins. Answers originate as model outputs and are expert reviewed/revised. Professional breadth rather than school-assessment rubrics. | Exclude under the current human-origin answer requirement; possible future study only if that requirement changes. |
| FairytaleQA / NarrativeQA | Long narrative context, but questions and references frequently brief; no complete official marking-point rubric for every item. | Exclude from this main corpus. Do not add them merely to reach four-digit split counts. |
| AP free responses | Strong content/rubrics, but official permissions policy prohibits the planned AI use/training. | Exclude. Do not acquire a third-party mirror to evade the policy. |
| GAOKAO-Bench | Genuine subjective exam subset, primarily Chinese. | Exclude from the English study; no automatic translation to manufacture English coverage. |
| K-12EduBench / BLUEX v2 | Language mismatch and LLM-produced reasoning annotations or marking criteria. | Exclude under current constraints. |
| ASAP-AES / ASAP-SAS / SciEntsBank / BEETLE | Graded student-response resources; many responses per few prompts; usually brief answers. | Grader research references, not primary question sources. |
| Regents / NAEP / PISA | Authentic assessment methodology, potentially useful released items, but no record-level eligible-count/rights audit completed here. | Reserve expansion routes; not approved substitutes in the first teammate assignment. |

## Important audit findings

1. **LEXam's headline size is misleading for our English-only task.** Its 2,841 open questions include 2,325 German questions. There are two repeated normalized English stems; repeated stems do not alone establish duplicate full tasks. Of 66 English course-year groups, 43 occur in both source dev and test. This is an exam-family overlap warning, not proof of exact case leakage. Reconstruct parent cases and keep connected questions together before allocating our splits.
2. **SQuALITY does have long answers, but not long question stems.** Its four references must stay attached to one question; they are not four originals. The 203 repeated normalized question strings are expected templates across different stories, not 203 duplicate tasks. A full-task duplicate check must include context.
3. **Free-form is not synonymous with paragraph-length.** QASPER is the clearest measured example. A benchmark supporting a free_form_answer field is insufficient evidence of useful essay-answer coverage.
4. **A reference answer is not automatically an executable rubric.** LEXam often needs careful human decomposition into criteria. SciEx's human grades belong to existing responses and cannot score our new responses automatically.
5. **Official marking schemes are more than keyword lists.** CBSE Business Studies Q21A awards any three qualifying points from six; Biology Q31B separates transcription machinery and RNA-processing points. Preserve capped credit, alternative answers and source conditions. Do not require all supplied examples or count the same point twice.

## Selection rules for the combined collection

Accept only authentic English educational questions requiring an explanation, comparison, justification or application of concepts. Prefer naturally substantial scenarios with multiple meaning-preserving rewriting opportunities. A concise question can qualify when the task itself permits substantive restructuring; record its limited scope honestly. No padding or unrelated passage concatenation.

The record must contain the complete stem, required shared case/passage, all requested subparts, original reference or value points, marking instructions, maximum marks when officially available, source identity and exact locators. Entirely numeric, yes/no, one-term identification, drawing-only, code-output-only and grammar/style-analysis tasks do not belong in the initial corpus. For diagram-dependent items, use an official accessible text alternative with its own identifier, or exclude; never invent a textual replacement.

Reject missing reference material, unresolved “see previous question” dependencies, truncated cases, mismatched question/key versions and references too incomplete to support reproducible grading. Keep legal questions tied to exam year/jurisdiction. Do not rewrite a source answer to look longer. Original point-form answer keys are acceptable when they support a coherent substantive response.

Convert official marking guidance into structured fields manually. Human-derived criteria must identify their reference span and be labelled human-derived; they must not be represented as an official rubric. Unknown marks remain null. No LLM-generated questions, answers, scoring criteria, translation or paraphrases during collection.

## Rights and publication disposition

- [LEXam dataset](https://huggingface.co/datasets/LEXam-Benchmark/LEXam): CC-BY-4.0 is declared. Retain attribution, source revision, changes and original IDs. Check third-party elements per item.
- [SciEx paper](https://aclanthology.org/2024.emnlp-main.647.pdf): declares CC-BY-NC-SA-4.0; [dataset](https://huggingface.co/datasets/tuanh23/SciEx) requires accepting access conditions. Preserve access terms and license; do not relabel a mixed-source collection as uniformly CC-BY.
- [CBSE website policy](https://www.cbse.gov.in/cbsenew/documents/WEBSITE_POLICY_U.pdf): describes accurate, attributed reproduction with exclusions for identified copyrighted material. [CBSE results-site policy](https://results.cbse.nic.in/copyright-policy/) additionally refers to permission. Neither is being treated here as an explicit blanket license for modified training data. Record document-specific terms and resolve the intended research, adaptation, training and redistribution use through the institution before marking rights approved. Inventory and source inspection may proceed; unresolved material stays out of a released/training dataset.
- [College Board permissions form](https://form.collegeboard.org/f/copyright-trademark-permission-request): states that AI use is not granted and AI training is not permitted. Therefore AP is excluded from this recommendation, even though it is a strong content match.

These are source-selection findings, not instructions to contact anyone. No permission request or external message has been sent.

## How to allocate the work

Use the self-contained [single-person collection task](../../DATASET_COLLECTION_TASK.md). One person collects and combines the candidates, source manifests and rejection reasons. Shared cases, duplicate exam versions and rights eligibility must be resolved before global train/validation/test allocation. The schema and its validation report in this audit folder record the earlier proposal; they are historical audit evidence, not the current collection specification.

For the preferred CBSE corpus: Teammate A handles Biology/Chemistry, with SciEx as a conditional small technical supplement. Teammate B handles Business Studies/Economics, with LEXam English as a separate candidate challenge subset. History/Political Science are later expansion priorities. This balances actual scientific and social-science collection instead of giving one teammate an already-dominant narrative bank.

If CBSE's intended reuse cannot be cleared, do not pretend SciEx plus English LEXam can replace it at the desired scale. They supply fewer than 611 raw English entries in total before filtering. Proceed with a smaller licensed pilot or audit a new source; no four-digit-per-split promise is justified.

## Evaluation and readiness requirements

First collect 20 complete candidates per teammate, cross-review them, and assess whether humans can grade answers consistently from the provided references and instructions. These are pilot review samples, not extra experimental splits. A domain-qualified reviewer is needed for specialist legal/technical correctness; two collectors checking transcription do not constitute expert semantic validation.

Keep exactly three final splits. Retain upstream split labels as provenance; they are not additional distributions. Preserve official separation where compatible, but group shared cases/exams and all related items before any allocation. Treat LEXam/SciEx challenge items as source-labelled subgroups within the relevant split, not new fourth/fifth splits. Do not train on a benchmark's held-out challenge questions or their paraphrases.

Freeze original tasks, reference answers, rubrics and grouping before generating question variations. Scoring must be based on the same canonical original task and rubric, with variant identity hidden from graders. Use humans as the primary grader if the no-generative-judge constraint remains; do not claim keyword matching is a validated paragraph grader. Any future LLM judge requires explicit methodological choice and human calibration on both original and rewritten answers.

Use paired normalized rubric-score changes and required-point coverage, with results separated by source/subject. Paraphrased correct answers need not share wording. An identical candidate answer should receive the same score regardless of which question variation produced it. Include stronger and weaker responses in grader validation, and measure agreement/error rather than assuming that a rubric solves grading.

The existing MCQ scorer cannot perform this experiment unchanged: it must generate responses and retain full output, decoding settings, context policy and truncation flags. More difficult baseline questions do not by themselves prove perturbation sensitivity. Demonstrate a meaning-checked development effect before scaling or fine-tuning; evaluate improvement on an untouched held-out set with matched training controls.

## Source entry points

- CBSE [subject list](https://cbseacademic.nic.in/SQP_CLASSXII_2025-26.html), [archive](https://cbseacademic.nic.in/sqp_archive.html), [board marking schemes](https://www.cbse.gov.in/cbsenew/marking-scheme.html).
- SciEx [paper](https://aclanthology.org/2024.emnlp-main.647/), [repository](https://github.com/TuAnh23/SciEx), [gated dataset](https://huggingface.co/datasets/tuanh23/SciEx).
- LEXam [dataset](https://huggingface.co/datasets/LEXam-Benchmark/LEXam), [repository](https://github.com/LEXam-Benchmark/LEXam).
- SQuALITY [versioned files](https://github.com/nyu-mll/SQuALITY/tree/main/data/v1-3/txt), [license](https://github.com/nyu-mll/SQuALITY/blob/main/data/LICENSE).
- QASPER [official dataset card](https://huggingface.co/datasets/allenai/qasper); official S3 release URLs/hashes are recorded in `qasper_downloads.json`.
- ExpertQA [release](https://huggingface.co/datasets/cmalaviya/expertqa), [paper](https://aclanthology.org/2024.naacl-long.167/).
