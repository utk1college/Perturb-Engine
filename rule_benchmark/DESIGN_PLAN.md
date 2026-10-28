# Updated design plan

Date: 28 October 2026. Status: proposed implementation protocol; no refactor,
new source acquisition, dataset generation or model execution is claimed here.

## 1. Problem and research questions

**Evaluating and Improving the Reliability of Large Language Models Under Input Perturbation.**

The educational setting supplies authentic questions and reference answers.
Our contribution is the engineered perturbation pipeline, its documented limits,
the derived benchmark and the controlled before/after experiment.

Investigate whether models:

1. Preserve correctness under changes to vocabulary and grammatical structure.
2. Improve through rule-generated augmentation beyond original-only training.
3. Transfer improvements to transformations or combinations absent from training.
4. Remain sensitive to actual meaning changes, on a separate diagnostic collection.

Do not claim a novel training algorithm, universal meaning verification or
publication readiness merely because the generator has no LLM.

## 2. Current work and what this plan supersedes

Update: the owner subsequently requested removal of the old v1 candidate
collection and its reports. Those files are removed from the current checkout.
Keep original benchmark source snapshots and completed model experiments intact. The removed v1 build had 14,113 candidate-bearing originals,
24,149 candidate rewrites and 24,107 deterministically selected rewrites. Of the
originals, 9,994 have two selected families and 4,119 have one. About 94% of selected
rewrites are answer-list wording/fronting changes; RACE dominates source coverage.
This is engineering evidence, not the final broad-subject benchmark.

This plan supersedes variable one/two-rewrite groups for the **new primary
collection**, four-choice-only assumptions, selection purely by rule-name order,
and treating shallow answer-list changes as the main linguistic contribution.
The current source code does not implement these replacements yet.

The owner's blanket acceptance applies to existing candidate identities. Record
it as owner acceptance, not independent expert annotation. Newly generated or
changed text needs a new validation/review record; never silently inherit an old
candidate's verdict. No renewed approval of unchanged existing text is required.

## 3. Educational sources and subject breadth

Start with English, text-only, single-answer multiple-choice questions. Keep
the original answer choices, their count/order and required passages unchanged.
Do not fabricate questions or use LLM-produced expansions of benchmark datasets.
Audit original dataset provenance; published human-authored templates or
crowdsourced questions are not the same as LLM-generated source questions.

| Source | Subject contribution | Planned role |
|---|---|---|
| ARC Easy/Challenge, OpenBookQA, SciQ | School science | Reuse pinned original sources; official train/validation/test |
| RACE | Reading comprehension | Reuse original sources; keep passages; sample so volume does not dominate |
| AQuA-RAT | Mathematics and algebraic word problems | Add after source audit; preserve official train/dev/test; omit rationales |
| MedQA, English | Professional medical education | Candidate addition after source audit; use original labelled splits and unchanged clinical context |
| MMLU | STEM, humanities, social sciences, business and professional subjects | Broad held-out transfer; preserve subject labels; exclude historical project questions |
| AGIEval, eligible English MCQ subsets | Entrance exams, quantitative, reading and logical reasoning | Additional held-out evaluation after auditing provenance and overlap |

Primary source references: [ARC](https://huggingface.co/datasets/allenai/ai2_arc),
[OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa),
[SciQ](https://huggingface.co/datasets/allenai/sciq),
[RACE](https://huggingface.co/datasets/ehovy/race),
[AQuA](https://github.com/google-deepmind/AQuA),
[MedQA](https://github.com/jind11/MedQA),
[MMLU](https://huggingface.co/datasets/cais/mmlu),
[AGIEval](https://github.com/ruixiangcui/AGIEval).

These are an initial declared collection, not all reputed benchmarks. New
additions are conditional on accessible reference answers, usable splits,
provenance and applicable redistribution terms. Pin exact revisions before use.
Do not assume that a code repository's license automatically covers exam text.

Support four and five options initially so AQuA does not require removing a
distractor. Keep score reports separated by option count. Other cardinalities,
multiple-correct questions, image-dependent questions and free response are
explicitly deferred. Never invent missing test labels.

MMLU auxiliary_train is excluded: its mixed source provenance risks overlap.
AGIEval includes material from other benchmarks, including AQuA; duplicated
material must not be represented as independent transfer evidence. Evaluation-only
sources stay out of training. Broad evaluation subject coverage does not mean
that every subject is represented in fine-tuning; publish both coverage tables.

## 4. Split and collection policy

Assign roles before generating variants:

- Rule development: designated groups drawn only from official training data.
- Training: remaining eligible official training groups.
- Validation: official development/validation data, used for model decisions.
- Test: official test groups, unopened for model-driven method changes.
- Transfer: designated evaluation-only sources/subjects.

Where a source lacks a suitable split, keep it evaluation-only for this round
rather than inventing a train/test ratio. Record original split names separately
from our experimental roles. Fix any sampling budgets before inspecting model
predictions. Keep questions sharing a passage, source problem or known template
instance together; do not put their variants in different roles.

Check normalized originals, full contexts and choices, reordered-option matches,
historical collections, source ancestry and final generated texts across roles.
Quarantine conflicting references. Export suspected semantic duplicates for
resolution; exact checks cannot prove complete semantic deduplication. No
unverified similarity cutoff is an acceptance rule. Public datasets cannot be
guaranteed absent from model pretraining.

Use declared budgets by educational area, source, subject and rule family, based
on measured eligible coverage, review effort and compute. Do not choose budgets
to improve model results. Report full-pool attempted and accepted counts as well
as selected counts. No source should dominate merely because it is larger.
Report per-source/per-subject results and an explicitly defined equal-source
average alongside pooled results; disclose subjects without usable coverage.

## 5. Perturbation engine

The generator receives only the question stem. It does not receive choices,
reference answer, explanation or model predictions. Proposal construction and
checking become separate functions. A checker may inspect choices/context to
detect introduced answer cues and broken references.

spaCy grammatical analysis and inflection libraries may remain. There is no
generative LLM, LLM judge, embedding-similarity acceptance gate or NLI cutoff.
We author the rules and their applicability conditions. Credit external linguistic
resources rather than copying a benchmark generator or claiming standard grammar
as a new discovery.

For supported constructions, record the action/relation, its participants, which
participant/property is requested, tense, number, negation, modifiers and condition
scope. Example: 'Which organ produces insulin?' asks for the producer in the
relation produce(producer, insulin). A rewrite must not turn it into a request
for the product. This is a small supported representation, not a general semantic
parser or proof that every English interpretation has been captured.

| Family | Extend or add | Required restriction |
|---|---|---|
| Lexical | Contextual academic phrases and verb substitutions | Match grammatical use and sense; preserve modality and technical meaning |
| Voice | Active/passive questions with explicit participants | Preserve requested role, arguments, tense and scope; handle supported complements |
| Question structure | Function/purpose/role and other audited constructions | Same requested relation and answer type; no added presupposition |
| Conditions | Initial/final if/when clauses | Preserve attachment and scope; reject unsupported nesting/reference |
| Comparisons | Explicit equivalent relational statements within stems | Preserve entities, relation direction, degree and strictness |
| Fact order | Independent facts about explicitly named objects | No temporal, causal or pronoun dependency; keep question unchanged |

Do not automatically allow every VerbNet alternation: some omit arguments or
alter implications. Do not replace technical terms with definitions that could
reveal the answer. Initially preserve quantities, units and formulas. Pragmatic
framing, noise/typos, broad pronoun replacement and unrestricted WordNet synonym
substitution are outside the primary collection.

Move answer-list substitution/fronting into a separately labelled **shallow
control**. They may remain useful comparisons but cannot fill the main collection
while being reported as deeper linguistic coverage.

## 6. Exactly two rewrites per primary question

Each retained primary group must have exactly:

1. The original question.
2. One lexical rewrite affecting the actual question content.
3. One syntactic rewrite affecting its grammatical construction.

Both must be distinct from the original and each other, satisfy their rule
conditions and have recorded acceptance. Candidates must not be selected using
which ones fool the evaluated model. Choose by a published deterministic schedule
with explicit source/rule budgets, not a semantic-distance score or alphabetical
rule-name bias. If both families cannot be produced, retain the question in
coverage accounting and a separate incomplete pool; exclude it from the primary
three-version collection. Do not mislabel two syntactic variants as lexical plus
syntactic, or use filler merely to reach a target count.

Final size follows feasibility. With N retained originals there are exactly 2N
rewrites and 3N total versions. If N were 14,113, that would be 28,226 rewrites
and 42,339 versions. That is arithmetic, not a promised achievable dataset size.
Report counts separately for every experimental split.

## 7. Validation and evidence

Each rule needs positive examples and deliberate failure cases. Check edits,
protected literals, roles, agreement, tense, requested information, scope,
complete grammatical form and passage references. Test nearby invalid changes
such as reversed participants, dropped conditions, can/must and at-least/more-than.
Reversing a rewrite successfully is a useful check, not proof of equivalence.

Review the original, both rewrites, required context and all options together.
Preserve the correct option and avoid newly correct distractors. Matching a gold
letter is necessary but insufficient: the questions must still ask the same thing.
Record verdicts, reasons and reviewer provenance. Source errors, disagreements
and failures stay visible. Acceptance may be owner-reviewed; identify that
honestly and distinguish it from independent expert verification.

For every candidate retain source revision/row, group ID, original text, unchanged
choices/reference, rule/version, recognized structure, edit trace, check outcomes,
review record and exclusion reason. Freeze text and manifests only after the
designated review is recorded. Any changed text receives a new identity.

## 8. Experiment and generalization conditions

Primary comparison for one selected model:

- Unchanged pretrained model.
- Original-only fine-tuning.
- Original plus richer rule-generated rewrites.

Add the existing shallow-control augmentation arm if the written compute budget
supports it. It isolates the benefit over easy template changes. Do not turn this
into a parameter grid. Start with one model; add another as a separate replication
within the available budget. Model revisions and starting hyperparameters are
fixed in the executable protocol before new evaluation.

Both trained primary arms use the same source questions and three presentation
positions per group per epoch. The original-only control repeats the original
three times; augmentation uses original + lexical + syntactic. Match seeds,
optimizer settings and update counts, and record actual token totals. State the
remaining token difference rather than claiming exact token matching.

Use the same tokenizer, prompt, precision, scorer and option count for all arms.
Generalize conditional letter scoring and answer-only loss to A-D/A-E. Exclude an
entire group from all arms if any version exceeds the common token budget; never
silently truncate. Use fresh adapters from the same pretrained base. For final
claims, use seeds 42/123/2026, one fixed final selection procedure and paired
question-level uncertainty estimates. Validate GPU loading, one training update,
saved-adapter reload and scorer behavior before a full job.

Designate separate held-out evaluation conditions before model results:

1. New questions using familiar rule families.
2. New questions pairing familiar transformations with vocabulary/verb groups
   not exposed to those transformations during augmentation training.
3. A smaller challenge collection with an entire transformation family withheld
   from augmentation training, or reviewed combinations seen only separately.

Keep the primary lexical/syntactic labels accurate. Mixed-rule combinations, if
used, belong to a separately labelled challenge collection with explicit counts;
they do not silently replace a primary lexical or syntactic version. Rule work
uses rule-development examples, not held-out model success/failure.

An optional separate diagnostic may change meaning and recompute the correct
answer for explicitly supported facts/comparisons. This asks whether training
encourages repeating answers even when meaning changes. Its changed labels must
never enter the meaning-preserving flip-rate pool. It is not required to complete
the primary experiment.

## 9. Metrics and interpretation

Keep the requested metrics, with explicit counts:

- Original accuracy and rewrite accuracy, also separately lexical/syntactic.
- Correct-to-wrong flip rate: wrong rewrite predictions whose original prediction
  was correct, divided by all original-correct original/rewrite pairs.
- Total answers changed and change percentage across original/rewrite pairs,
  including wrong-to-wrong changes.

For N complete primary groups, the rewrite-pair count is 2N. The conditional flip
denominator is twice the number of correctly answered originals for that model
run. An empty denominator is undefined, not zero. Supplementary all-three-correct
accuracy may remain, but does not replace the requested metrics.

Report each source, subject, transformation, option count and held-out condition.
Interpret raw changed-answer counts only with their denominators. Bootstrap
source questions with all three versions together; average seed differences
within each draw. Do not treat variants or seeds as independent questions.
Freeze test access after validation decisions and before final testing. Method
changes driven by seen test results make subsequent reuse exploratory.

## 10. Refactor map

| File/area | Keep | Change or remove |
|---|---|---|
| sources.py | Pinning, provenance, reference mapping, source checks | Explicit source registry; audited additions; four/five-option support; omit explanations |
| engine.py | Working guarded rules and regression examples | Separate proposal/checking; structured applicability; richer rules; move list edits to shallow control |
| build.py | History, grouping, leakage audit, immutable outputs | Source/subject/rule sampling manifest; complete-group and incomplete-pool exports; held-out rule assignments |
| prepare.py | Review identities, hashes, audit records | Require exactly lexical + syntactic for primary seal; preserve owner-review provenance |
| experiment.py | Answer-only training, matched inputs, reload checks | Consume new seal; A-E support; three fixed presentations; explicit arm/seed/final-plan checks |
| metrics.py | Paired uncertainty and explicit denominators | Validate complete primary groups; A-E support; per-subject/source averages and labelled challenge reports |
| tests | Regression, split, scorer and adapter tests | Add role/scope mistakes, variable options, exact group counts and transformation-exposure checks |
| Documentation | Historical reports and build manifests | New protocol, source inventory, coverage table, validation record and execution runbook |

Refactor this package in place, with a new build/protocol version. Avoid a second
framework. Leave legacy src/, old datasets and completed experiments intact.
Remove obsolete helpers/imports only after their replacements pass relevant checks.
Do not install changes into or pull the old pinned lab checkout.

## 11. Execution sequence and completion criteria

1. **Plan:** publish this document and make the next action explicit.
2. **Source audit:** inventory subject/split/option/provenance coverage, pin usable
   new sources, identify overlap and publish the acquisition/eligibility manifest.
3. **Refactor:** implement the map above, preserve regression behavior and require
   primary groups to contain exactly two labelled rewrites.
4. **Feasibility:** run only designated development questions; inspect examples
   across sources and rules, revise broken rules, and record coverage/failures.
5. **Freeze construction:** declare sampling and held-out-rule allocations from
   feasibility and compute/review budgets before full dataset creation.
6. **Build and review:** create a new dataset identity, resolve duplicate flags,
   record acceptance and publish exact split/subject/rule counts; seal the result.
7. **GPU smoke and protocol:** test the real execution path in a separate follow-up
   environment; document model choice, revisions, training budget and settings.
8. **Run and report:** baseline, matched training arms, final seed runs, paired
   evaluations and separate reports preserving negative findings and limitations.

Every source group is accounted for; every primary group has exactly three
versions; role leakage checks pass; each selected rewrite has an acceptance
record; new model claims wait for completed execution evidence. Failure to produce
two usable rewrites is a coverage result, not a reason to weaken checks.

Push code, plans, source/build manifests, aggregate audits and appropriate safe
reports to GitHub in reviewable commits. Publish derived question text only after
checking applicable source terms; otherwise provide reconstruction scripts and
identities. Keep model weights, private backups, caches and local review records
out of an indiscriminate push.

## 12. Literature and novelty boundaries

- [Question semantics](https://www.cambridge.org/core/books/abs/cambridge-handbook-of-formal-semantics/questions/E8267A9ADB06F571DD323FB6FF87FE5A): preserve the information requested and answerhood conditions.
- [VerbNet](https://verbs.colorado.edu/verbnet/): investigate verb-specific roles and alternations; class membership alone is not an equivalence guarantee.
- [Natural logic](https://aclanthology.org/W09-3714/): lexical edits interact with structure and scope.
- [PPDB 2.0](https://aclanthology.org/P15-2070/): distinguish equivalence from directional entailment; do not import score thresholds.
- [HANS](https://aclanthology.org/P19-1334/): control surface shortcuts with structural counterexamples.
- [COGS](https://aclanthology.org/2020.emnlp-main.731/): evaluate unfamiliar combinations of familiar elements.
- [PopQA-TP](https://aclanthology.org/2023.gem-1.12/): template-generated QA paraphrase benchmarks already exist.
- [MCQFormatBench](https://aclanthology.org/2025.gem-1.69/) and [benchmark paraphrase evaluation](https://doi.org/10.3233/FAIA251363): format/paraphrase sensitivity is established prior work.
- [Contrast sets](https://aclanthology.org/2020.findings-emnlp.117/): distinguish stability to equivalent wording from appropriate response to meaning changes.

The proposed contribution is the particular education-focused construction,
documented preservation conditions and controlled evidence of transfer. Whether
it constitutes a publishable novel contribution requires comparison with related
systems and the eventual results. No first-of-its-kind claim is established.
