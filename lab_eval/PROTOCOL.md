# Evaluation protocol (fixed before any test result is seen)

**Question:** Do open-weight LLMs give worse long answers when an education question is reworded without changing its meaning? Which kind of rewording hurts most?

## What is measured

- **Models.** Qwen2.5-7B-Instruct (`a09a3545`) and Llama-3.1-8B-Instruct (`0e9e39f2`), with no fine-tuning.
- **Conditions per item.**
  - `original`;
  - up to three rewrites, one per type: `lexical`, `syntactic`, `discourse`. These come from the perturbation engine v3 (`c4cec6ab37185a4c`) and are meaning-checked;
  - `null`: the first space of the question is doubled. The wording is unchanged but the tokens change.

  `null` is the **noise floor**. Under greedy decoding, any input change can change the answer, so a rewording effect only counts if it is larger than the effect of `null`.
- **Prompt.** One fixed system prompt (`config.json → generation.system_prompt`), each model's native chat template, and the question text as the only user content. Greedy decoding, max 768 new tokens. (The limit was 400 in the first draft; the S0 smoke test truncated 43% of Qwen answers, so it was raised to 768, and the judge limit from 320 to 512, before any real run.)
- **Judge.** Prometheus-2 7B (`prometheus-eval/prometheus-7b-v2.0@66ffb1fc`), Apache-2.0, from the Mistral family, so it is neither model's family. It uses its official absolute-grading prompt with a 1–5 rubric (`config.json → judge.rubric`).
  - The judge sees the **original** question, the human reference answer (first 450 words) and the response. It is never told the model or the condition.
  - The score is the probability-weighted mean of the digits 1–5 at the score position, a continuous value from 1.0 to 5.0. The written digit is also stored.

## Validity checks (all must pass before test is judged)

1. **Gates per stage:**
   - empty answers ≤ 2%, truncated ≤ 15%, template leak ≤ 1%, repetition loops ≤ 5%;
   - judge parse failures ≤ 3%;
   - median probability mass on the digits ≥ 0.90.
2. **Judge sanity probes** (40 pilot items): the reference answer scored against itself must average ≥ 4.0, and another question's reference must average ≤ 2.0.
3. **Frontier cross-check:** Claude Sonnet scores 120 dev answers blind with the same rubric, spread over score bands. Usable if Spearman ≥ 0.6 and agreement within 1 point ≥ 0.85.
4. When 1–3 pass on dev, the protocol is **frozen** (`control/FROZEN`). After that, nothing in the prompt, rubric, judge, data or analysis changes. A bug fix that changes scores requires re-judging all stages and is logged in `results/DECISIONS.md`.

## Analysis (pre-registered)

For each model × condition, paired on the same item, with Δ = score(rewrite) − score(original):

| Metric | Role |
|---|---|
| **Mean Δ** with 95% bootstrap CI (2,000 resamples of items) and a paired sign-flip permutation p-value | **Primary**: does rewording lower quality on average? |
| % change = mean Δ / mean original score | Primary, as a readable size |
| **Instability beyond the noise floor** = mean \|Δ_type\| − mean \|Δ_null\| on the same items, with 95% CI | **Primary**: does rewording make answers less consistent than a no-op change? |
| Worse rate (Δ ≤ −0.5), better rate (Δ ≥ +0.5), and good→bad (original ≥ 4, rewrite ≤ 2.5) | Secondary |
| Breakdowns by track, source, subject group and question length; the subset of items that have all three types | Secondary |

- **Splits.** Dev (S0–S2) is used for checks and the freeze decision. Test (S3 core, then S4 rest) gives the reported results. S3 alone is a complete, stratified result: all exam and reference test items, plus 70 Stack Exchange items per subject group, with the null control.
- **Reporting.** All results are reported as measured, including null results. The two primary metrics answer different questions: a model can be unchanged on average but unstable per item, and that is itself a robustness failure.

## Known limitations recorded before the run

- **MedQuAD references.** About 20 of the 500 have words glued together where the upstream scrape dropped an em-dash (e.g. "stomachliningknown as the mucosais"). This is in the MedQuAD source itself. Both sides of every pair use the same reference, so the paired Δ is not biased.
- **Short rewrites.** The `discourse.frame` rewrite adds one neutral opening sentence, so its prompt is slightly longer.
- **Judge self-consistency.** The judge is deterministic, so re-judging gives the same score. Judge error is estimated by the Sonnet cross-check and the probes, not by repeated runs.
