# MCQ comparison, split test

Accuracy = argmax of answer-letter logits. Flip metrics are on questions that have that rewrite; null is the
same question with one doubled space (noise floor). **Excess change** = answers changed by the rewrite minus
answers changed by the null, same questions. Discourse is a held-out rewrite type (never trained on).

## llama (1754 questions; models: base)

### All rewrites

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 645 | 63.7% | 62.9% | 4.1% | 5.1% | 6.5% | 3.6% | +2.9 pp [+1.1, +5.0] |
| base | syntactic | 1648 | 56.3% | 57.1% | 5.2% | 8.5% | 9.8% | 3.5% | +6.3 pp [+4.9, +7.8] |
| base | discourse | 1754 | 56.7% | 58.3% | 6.0% | 11.5% | 13.2% | 3.4% | +9.9 pp [+8.2, +11.6] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|

### Strong rewrites only (fallback rules excluded)

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 312 | 70.2% | 69.2% | 2.3% | 2.2% | 4.2% | 2.2% | +1.9 pp [+0.3, +3.8] |
| base | syntactic | 457 | 52.3% | 53.2% | 6.7% | 9.2% | 11.8% | 3.5% | +8.3 pp [+5.3, +11.6] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|

## qwen (1754 questions; models: base)

### All rewrites

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 645 | 78.6% | 78.4% | 1.2% | 3.6% | 2.3% | 2.3% | +0.0 pp [-1.1, +1.1] |
| base | syntactic | 1648 | 75.9% | 75.4% | 2.4% | 5.3% | 4.2% | 3.0% | +1.3 pp [+0.4, +2.2] |
| base | discourse | 1754 | 76.0% | 74.3% | 3.5% | 4.0% | 5.1% | 3.1% | +2.0 pp [+1.0, +3.1] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|

### Strong rewrites only (fallback rules excluded)

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 312 | 81.1% | 81.4% | 0.8% | 5.1% | 1.9% | 2.6% | -0.6 pp [-2.6, +1.0] |
| base | syntactic | 457 | 75.3% | 73.3% | 4.1% | 4.4% | 5.7% | 4.4% | +1.3 pp [-0.7, +3.5] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|

