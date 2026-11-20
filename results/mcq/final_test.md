# MCQ comparison, split test

Accuracy = argmax of answer-letter logits. Flip metrics are on questions that have that rewrite; null is the
same question with one doubled space (noise floor). **Excess change** = answers changed by the rewrite minus
answers changed by the null, same questions. Discourse is a held-out rewrite type (never trained on).

## llama (1754 questions; models: base, standard, ppcl, ours)

### All rewrites

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 645 | 63.7% | 62.9% | 4.1% | 5.1% | 6.5% | 3.6% | +2.9 pp [+1.1, +5.0] |
| base | syntactic | 1648 | 56.3% | 57.1% | 5.2% | 8.5% | 9.8% | 3.5% | +6.3 pp [+4.9, +7.8] |
| base | discourse | 1754 | 56.7% | 58.3% | 6.0% | 11.5% | 13.2% | 3.4% | +9.9 pp [+8.2, +11.6] |
| standard | lexical | 645 | 77.4% | 77.5% | 1.4% | 5.5% | 3.3% | 2.0% | +1.2 pp [-0.5, +2.8] |
| standard | syntactic | 1648 | 72.0% | 71.6% | 3.0% | 6.3% | 5.6% | 2.9% | +2.7 pp [+1.6, +3.8] |
| standard | discourse | 1754 | 72.3% | 72.0% | 2.5% | 5.6% | 4.9% | 2.9% | +2.0 pp [+1.0, +3.0] |
| ppcl | lexical | 645 | 76.6% | 76.6% | 1.8% | 6.0% | 4.8% | 2.5% | +2.3 pp [+0.5, +4.2] |
| ppcl | syntactic | 1648 | 71.4% | 71.2% | 2.9% | 6.4% | 6.4% | 3.2% | +3.2 pp [+1.9, +4.5] |
| ppcl | discourse | 1754 | 71.8% | 71.0% | 2.7% | 4.2% | 4.9% | 3.1% | +1.8 pp [+0.7, +2.8] |
| ours | lexical | 645 | 76.4% | 76.3% | 2.4% | 7.2% | 5.1% | 2.3% | +2.8 pp [+0.9, +4.7] |
| ours | syntactic | 1648 | 70.6% | 70.4% | 2.6% | 5.6% | 5.9% | 1.8% | +4.1 pp [+3.0, +5.2] |
| ours | discourse | 1754 | 71.0% | 71.3% | 2.2% | 6.5% | 5.0% | 1.8% | +3.2 pp [+2.2, +4.3] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | +1.6 pp [-0.8, +3.9] | -1.2 pp [-2.9, +0.6] |
| ours - standard | syntactic | +1.4 pp [-0.1, +2.8] | -1.2 pp [-2.4, -0.2] |
| ours - standard | discourse | +1.3 pp [-0.1, +2.6] | -0.7 pp [-1.8, +0.3] |
| ours - ppcl | lexical | +0.5 pp [-1.9, +2.9] | -0.3 pp [-2.0, +1.6] |
| ours - ppcl | syntactic | +0.8 pp [-0.8, +2.5] | -0.8 pp [-2.2, +0.5] |
| ours - ppcl | discourse | +1.5 pp [+0.1, +3.0] | +0.3 pp [-1.0, +1.5] |
| ours - base | lexical | -0.2 pp [-2.9, +2.5] | +13.3 pp [+9.8, +17.1] |
| ours - base | syntactic | -2.2 pp [-4.0, -0.4] | +13.3 pp [+10.7, +15.8] |
| ours - base | discourse | -6.6 pp [-8.6, -4.6] | +13.1 pp [+10.7, +15.3] |
| ppcl - standard | lexical | +1.1 pp [-1.1, +3.3] | -0.9 pp [-2.3, +0.3] |
| ppcl - standard | syntactic | +0.5 pp [-1.0, +2.1] | -0.4 pp [-1.6, +0.8] |
| ppcl - standard | discourse | -0.2 pp [-1.7, +1.1] | -1.0 pp [-2.1, +0.1] |
| standard - base | lexical | -1.7 pp [-4.2, +0.6] | +14.6 pp [+11.3, +18.1] |
| standard - base | syntactic | -3.6 pp [-5.5, -1.8] | +14.5 pp [+12.1, +17.1] |
| standard - base | discourse | -7.9 pp [-10.0, -6.0] | +13.7 pp [+11.5, +16.1] |

### Strong rewrites only (fallback rules excluded)

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 312 | 70.2% | 69.2% | 2.3% | 2.2% | 4.2% | 2.2% | +1.9 pp [+0.3, +3.8] |
| base | syntactic | 457 | 52.3% | 53.2% | 6.7% | 9.2% | 11.8% | 3.5% | +8.3 pp [+5.3, +11.6] |
| standard | lexical | 312 | 82.1% | 81.4% | 1.6% | 3.6% | 2.6% | 2.2% | +0.3 pp [-1.9, +2.6] |
| standard | syntactic | 457 | 72.9% | 70.2% | 4.5% | 2.4% | 6.6% | 3.5% | +3.1 pp [+0.7, +5.7] |
| ppcl | lexical | 312 | 80.1% | 80.4% | 0.8% | 4.8% | 2.2% | 2.6% | -0.3 pp [-2.9, +1.9] |
| ppcl | syntactic | 457 | 72.0% | 70.5% | 4.3% | 5.5% | 9.0% | 3.7% | +5.3 pp [+2.6, +7.9] |
| ours | lexical | 312 | 79.8% | 80.1% | 1.2% | 6.3% | 3.5% | 2.2% | +1.3 pp [-1.0, +3.5] |
| ours | syntactic | 457 | 71.1% | 70.2% | 3.7% | 6.1% | 7.0% | 2.6% | +4.4 pp [+2.0, +6.8] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | +1.0 pp [-1.9, +3.8] | -1.3 pp [-4.2, +1.3] |
| ours - standard | syntactic | +1.3 pp [-1.3, +4.2] | +0.0 pp [-2.4, +2.2] |
| ours - ppcl | lexical | +1.6 pp [-1.9, +5.4] | -0.3 pp [-2.2, +1.9] |
| ours - ppcl | syntactic | -0.9 pp [-3.9, +2.4] | -0.2 pp [-2.8, +2.4] |
| ours - base | lexical | -0.6 pp [-3.5, +2.2] | +10.9 pp [+6.4, +16.3] |
| ours - base | syntactic | -3.9 pp [-7.9, +0.0] | +17.1 pp [+12.3, +21.9] |
| ppcl - standard | lexical | -0.6 pp [-3.8, +2.6] | -1.0 pp [-2.6, +0.6] |
| ppcl - standard | syntactic | +2.2 pp [-0.9, +5.5] | +0.2 pp [-2.2, +2.6] |
| standard - base | lexical | -1.6 pp [-4.2, +1.3] | +12.2 pp [+7.7, +17.3] |
| standard - base | syntactic | -5.3 pp [-9.2, -1.3] | +17.1 pp [+12.5, +21.7] |

## qwen (1754 questions; models: base, standard, ppcl, ours)

### All rewrites

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 645 | 78.6% | 78.4% | 1.2% | 3.6% | 2.3% | 2.3% | +0.0 pp [-1.1, +1.1] |
| base | syntactic | 1648 | 75.9% | 75.4% | 2.4% | 5.3% | 4.2% | 3.0% | +1.3 pp [+0.4, +2.2] |
| base | discourse | 1754 | 76.0% | 74.3% | 3.5% | 4.0% | 5.1% | 3.1% | +2.0 pp [+1.0, +3.1] |
| standard | lexical | 645 | 81.7% | 82.2% | 0.6% | 5.1% | 2.0% | 2.5% | -0.5 pp [-1.9, +0.9] |
| standard | syntactic | 1648 | 78.2% | 77.5% | 2.3% | 5.3% | 4.2% | 2.8% | +1.4 pp [+0.4, +2.4] |
| standard | discourse | 1754 | 78.2% | 78.5% | 1.3% | 6.0% | 3.1% | 2.7% | +0.4 pp [-0.5, +1.4] |
| ppcl | lexical | 645 | 82.5% | 82.3% | 0.8% | 2.7% | 1.7% | 1.7% | +0.0 pp [-1.2, +1.2] |
| ppcl | syntactic | 1648 | 78.1% | 78.0% | 1.4% | 4.4% | 3.2% | 2.1% | +1.0 pp [+0.1, +2.0] |
| ppcl | discourse | 1754 | 78.2% | 78.1% | 1.6% | 5.2% | 3.3% | 2.3% | +1.0 pp [+0.1, +2.0] |
| ours | lexical | 645 | 81.7% | 81.9% | 1.3% | 6.8% | 2.8% | 2.6% | +0.2 pp [-1.4, +1.6] |
| ours | syntactic | 1648 | 78.3% | 77.3% | 2.6% | 4.7% | 4.1% | 2.7% | +1.5 pp [+0.5, +2.4] |
| ours | discourse | 1754 | 78.3% | 78.2% | 1.7% | 5.5% | 3.3% | 2.6% | +0.7 pp [-0.2, +1.5] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | +0.6 pp [-1.2, +2.5] | -0.3 pp [-1.2, +0.6] |
| ours - standard | syntactic | +0.1 pp [-1.1, +1.2] | -0.2 pp [-1.0, +0.5] |
| ours - standard | discourse | +0.3 pp [-0.8, +1.3] | -0.3 pp [-1.0, +0.4] |
| ours - ppcl | lexical | +0.2 pp [-1.6, +1.7] | -0.5 pp [-1.7, +0.6] |
| ours - ppcl | syntactic | +0.4 pp [-0.8, +1.6] | -0.7 pp [-1.6, +0.2] |
| ours - ppcl | discourse | -0.3 pp [-1.5, +0.8] | +0.1 pp [-0.7, +0.9] |
| ours - base | lexical | +0.2 pp [-1.7, +1.9] | +3.4 pp [+1.1, +5.7] |
| ours - base | syntactic | +0.2 pp [-1.2, +1.5] | +1.9 pp [+0.5, +3.5] |
| ours - base | discourse | -1.3 pp [-2.6, -0.1] | +3.9 pp [+2.4, +5.5] |
| ppcl - standard | lexical | +0.5 pp [-1.2, +2.3] | +0.2 pp [-0.9, +1.4] |
| ppcl - standard | syntactic | -0.4 pp [-1.6, +0.9] | +0.4 pp [-0.5, +1.5] |
| ppcl - standard | discourse | +0.6 pp [-0.6, +1.8] | -0.4 pp [-1.3, +0.5] |
| standard - base | lexical | -0.5 pp [-2.2, +1.2] | +3.7 pp [+1.6, +6.0] |
| standard - base | syntactic | +0.1 pp [-1.2, +1.5] | +2.2 pp [+0.7, +3.8] |
| standard - base | discourse | -1.6 pp [-3.0, -0.3] | +4.2 pp [+2.7, +5.8] |

### Strong rewrites only (fallback rules excluded)

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 312 | 81.1% | 81.4% | 0.8% | 5.1% | 1.9% | 2.6% | -0.6 pp [-2.6, +1.0] |
| base | syntactic | 457 | 75.3% | 73.3% | 4.1% | 4.4% | 5.7% | 4.4% | +1.3 pp [-0.7, +3.5] |
| standard | lexical | 312 | 84.6% | 85.3% | 0.8% | 8.3% | 2.6% | 2.2% | +0.3 pp [-1.6, +2.2] |
| standard | syntactic | 457 | 79.0% | 76.8% | 4.2% | 5.2% | 6.3% | 2.6% | +3.7 pp [+1.5, +6.1] |
| ppcl | lexical | 312 | 85.6% | 85.6% | 0.4% | 2.2% | 1.6% | 1.3% | +0.3 pp [-1.3, +1.9] |
| ppcl | syntactic | 457 | 78.8% | 78.3% | 2.2% | 6.2% | 4.4% | 3.1% | +1.3 pp [-0.9, +3.5] |
| ours | lexical | 312 | 84.6% | 85.3% | 0.8% | 8.3% | 2.9% | 2.6% | +0.3 pp [-1.9, +2.6] |
| ours | syntactic | 457 | 79.9% | 78.3% | 3.6% | 6.5% | 5.9% | 2.8% | +3.1 pp [+0.9, +5.3] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | +0.0 pp [-2.2, +2.6] | +0.0 pp [-1.6, +1.6] |
| ours - standard | syntactic | -0.7 pp [-3.1, +1.8] | +1.5 pp [-0.2, +3.3] |
| ours - ppcl | lexical | +0.0 pp [-2.6, +2.2] | -0.3 pp [-1.6, +1.0] |
| ours - ppcl | syntactic | +1.8 pp [-0.9, +4.6] | +0.0 pp [-1.8, +2.0] |
| ours - base | lexical | +1.0 pp [-1.6, +3.5] | +3.8 pp [+1.3, +6.4] |
| ours - base | syntactic | +1.8 pp [-1.3, +4.8] | +5.0 pp [+2.0, +8.1] |
| ppcl - standard | lexical | +0.0 pp [-2.6, +2.6] | +0.3 pp [-1.6, +2.2] |
| ppcl - standard | syntactic | -2.4 pp [-5.3, +0.2] | +1.5 pp [-0.7, +3.7] |
| standard - base | lexical | +1.0 pp [-1.3, +3.2] | +3.8 pp [+1.3, +6.4] |
| standard - base | syntactic | +2.4 pp [-0.4, +5.5] | +3.5 pp [+0.7, +6.6] |

