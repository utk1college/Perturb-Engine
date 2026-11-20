# MCQ comparison, split validation

Accuracy = argmax of answer-letter logits. Flip metrics are on questions that have that rewrite; null is the
same question with one doubled space (noise floor). **Excess change** = answers changed by the rewrite minus
answers changed by the null, same questions. Discourse is a held-out rewrite type (never trained on).

## llama (1000 questions; models: base, standard, ppcl, ours)

### All rewrites

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 383 | 58.2% | 57.4% | 3.6% | 3.1% | 6.5% | 2.6% | +3.9 pp [+1.3, +6.5] |
| base | syntactic | 935 | 56.9% | 55.9% | 7.0% | 6.9% | 9.2% | 3.7% | +5.5 pp [+3.5, +7.4] |
| base | discourse | 1000 | 58.1% | 61.1% | 3.8% | 12.4% | 12.3% | 3.5% | +8.8 pp [+6.7, +11.0] |
| standard | lexical | 383 | 79.4% | 79.4% | 1.3% | 5.1% | 2.9% | 1.0% | +1.8 pp [+0.0, +3.7] |
| standard | syntactic | 935 | 76.6% | 77.0% | 1.7% | 7.3% | 3.6% | 2.1% | +1.5 pp [+0.3, +2.8] |
| standard | discourse | 1000 | 77.1% | 76.6% | 1.8% | 3.9% | 3.4% | 2.1% | +1.3 pp [+0.1, +2.5] |
| ppcl | lexical | 383 | 79.4% | 78.9% | 1.3% | 2.5% | 1.6% | 1.0% | +0.5 pp [-0.8, +2.1] |
| ppcl | syntactic | 935 | 75.8% | 76.0% | 2.4% | 8.4% | 4.8% | 2.4% | +2.5 pp [+1.2, +3.9] |
| ppcl | discourse | 1000 | 76.6% | 76.1% | 2.3% | 5.6% | 3.8% | 2.3% | +1.5 pp [+0.3, +2.8] |
| ours | lexical | 383 | 79.9% | 80.2% | 1.0% | 5.2% | 3.1% | 2.1% | +1.0 pp [-0.8, +3.1] |
| ours | syntactic | 935 | 76.3% | 76.0% | 2.1% | 5.9% | 4.4% | 2.4% | +2.0 pp [+0.6, +3.5] |
| ours | discourse | 1000 | 76.9% | 76.6% | 2.2% | 6.1% | 4.3% | 2.4% | +1.9 pp [+0.6, +3.2] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | -0.8 pp [-3.1, +1.6] | +0.8 pp [-1.3, +2.9] |
| ours - standard | syntactic | +0.5 pp [-1.2, +2.2] | -1.0 pp [-2.4, +0.3] |
| ours - standard | discourse | +0.6 pp [-1.0, +2.2] | +0.0 pp [-1.3, +1.3] |
| ours - ppcl | lexical | +0.5 pp [-1.8, +2.9] | +1.3 pp [-0.8, +3.7] |
| ours - ppcl | syntactic | -0.4 pp [-2.1, +1.3] | +0.0 pp [-1.5, +1.4] |
| ours - ppcl | discourse | +0.4 pp [-1.3, +2.1] | +0.5 pp [-0.9, +1.9] |
| ours - base | lexical | -2.9 pp [-6.0, +0.5] | +22.7 pp [+18.0, +27.4] |
| ours - base | syntactic | -3.4 pp [-5.7, -1.0] | +20.1 pp [+17.1, +23.4] |
| ours - base | discourse | -6.9 pp [-9.3, -4.4] | +15.5 pp [+12.4, +18.4] |
| ppcl - standard | lexical | -1.3 pp [-3.7, +1.0] | -0.5 pp [-2.1, +1.0] |
| ppcl - standard | syntactic | +1.0 pp [-0.6, +2.7] | -1.0 pp [-2.2, +0.4] |
| ppcl - standard | discourse | +0.2 pp [-1.5, +1.7] | -0.5 pp [-1.7, +0.6] |
| standard - base | lexical | -2.1 pp [-5.5, +1.3] | +21.9 pp [+17.2, +26.9] |
| standard - base | syntactic | -4.0 pp [-6.2, -1.7] | +21.1 pp [+18.0, +24.4] |
| standard - base | discourse | -7.5 pp [-10.0, -5.0] | +15.5 pp [+12.4, +18.4] |

### Strong rewrites only (fallback rules excluded)

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 153 | 60.1% | 60.8% | 1.1% | 3.3% | 3.3% | 0.7% | +2.6 pp [+0.0, +5.9] |
| base | syntactic | 224 | 47.8% | 47.3% | 7.5% | 6.0% | 8.5% | 3.6% | +4.9 pp [+1.3, +8.9] |
| standard | lexical | 153 | 83.0% | 83.7% | 0.0% | 3.8% | 0.7% | 0.7% | +0.0 pp [-2.0, +2.0] |
| standard | syntactic | 224 | 71.9% | 71.0% | 3.1% | 4.8% | 3.6% | 2.2% | +1.3 pp [-0.4, +3.6] |
| ppcl | lexical | 153 | 84.3% | 83.7% | 1.6% | 4.2% | 2.0% | 1.3% | +0.7 pp [-1.3, +3.3] |
| ppcl | syntactic | 224 | 71.9% | 69.6% | 4.3% | 3.2% | 4.9% | 1.3% | +3.6 pp [+0.9, +6.7] |
| ours | lexical | 153 | 82.4% | 83.0% | 0.8% | 7.4% | 2.6% | 2.0% | +0.7 pp [+0.0, +2.0] |
| ours | syntactic | 224 | 72.8% | 71.4% | 3.7% | 4.9% | 5.8% | 3.6% | +2.2 pp [-1.3, +5.8] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | +0.7 pp [-1.3, +2.6] | -0.7 pp [-3.9, +2.6] |
| ours - standard | syntactic | +0.9 pp [-3.1, +4.9] | +0.4 pp [-3.1, +4.0] |
| ours - ppcl | lexical | +0.0 pp [-2.6, +2.6] | -0.7 pp [-4.6, +3.3] |
| ours - ppcl | syntactic | -1.3 pp [-5.8, +3.1] | +1.8 pp [-1.8, +5.4] |
| ours - base | lexical | -2.0 pp [-5.2, +1.3] | +22.2 pp [+14.4, +30.1] |
| ours - base | syntactic | -2.7 pp [-8.0, +2.7] | +24.1 pp [+17.4, +30.8] |
| ppcl - standard | lexical | +0.7 pp [-2.0, +3.9] | +0.0 pp [-2.6, +2.6] |
| ppcl - standard | syntactic | +2.2 pp [-1.3, +5.8] | -1.3 pp [-4.0, +1.3] |
| standard - base | lexical | -2.6 pp [-6.5, +0.7] | +22.9 pp [+15.0, +31.4] |
| standard - base | syntactic | -3.6 pp [-7.6, +0.4] | +23.7 pp [+17.0, +30.8] |

## qwen (1000 questions; models: base, standard, ppcl, ours)

### All rewrites

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 383 | 82.0% | 81.2% | 2.2% | 5.8% | 3.1% | 2.3% | +0.8 pp [-1.0, +2.6] |
| base | syntactic | 935 | 79.7% | 79.0% | 2.3% | 5.8% | 4.0% | 1.6% | +2.4 pp [+1.2, +3.6] |
| base | discourse | 1000 | 79.9% | 79.7% | 1.5% | 5.0% | 2.9% | 1.6% | +1.3 pp [+0.2, +2.4] |
| standard | lexical | 383 | 88.0% | 87.5% | 1.5% | 6.5% | 2.6% | 1.3% | +1.3 pp [-0.3, +3.1] |
| standard | syntactic | 935 | 83.7% | 82.9% | 1.9% | 4.6% | 3.2% | 1.9% | +1.3 pp [+0.1, +2.6] |
| standard | discourse | 1000 | 84.3% | 83.5% | 2.0% | 5.7% | 3.3% | 1.8% | +1.5 pp [+0.6, +2.5] |
| ppcl | lexical | 383 | 87.7% | 87.7% | 1.5% | 10.6% | 2.6% | 1.6% | +1.0 pp [-0.5, +2.6] |
| ppcl | syntactic | 935 | 83.2% | 82.8% | 1.8% | 6.4% | 3.2% | 1.6% | +1.6 pp [+0.4, +2.9] |
| ppcl | discourse | 1000 | 83.8% | 83.2% | 1.7% | 4.9% | 2.4% | 1.6% | +0.8 pp [+0.0, +1.7] |
| ours | lexical | 383 | 88.3% | 87.2% | 1.5% | 2.2% | 2.1% | 2.1% | +0.0 pp [-1.6, +1.6] |
| ours | syntactic | 935 | 84.0% | 83.1% | 1.9% | 4.7% | 3.0% | 2.1% | +0.9 pp [-0.4, +2.0] |
| ours | discourse | 1000 | 84.5% | 83.7% | 1.8% | 4.5% | 2.8% | 2.0% | +0.8 pp [-0.1, +1.8] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | -1.3 pp [-3.7, +0.8] | -0.3 pp [-1.8, +1.0] |
| ours - standard | syntactic | -0.4 pp [-1.8, +1.0] | +0.2 pp [-0.6, +1.1] |
| ours - standard | discourse | -0.7 pp [-1.9, +0.4] | +0.2 pp [-0.6, +1.0] |
| ours - ppcl | lexical | -1.0 pp [-3.7, +1.3] | -0.5 pp [-2.1, +1.0] |
| ours - ppcl | syntactic | -0.7 pp [-2.2, +0.7] | +0.3 pp [-0.9, +1.5] |
| ours - ppcl | discourse | +0.0 pp [-1.3, +1.2] | +0.5 pp [-0.4, +1.5] |
| ours - base | lexical | -0.8 pp [-3.1, +1.3] | +6.0 pp [+2.9, +9.1] |
| ours - base | syntactic | -1.5 pp [-3.2, +0.1] | +4.1 pp [+2.1, +6.0] |
| ours - base | discourse | -0.5 pp [-1.9, +1.0] | +4.0 pp [+2.2, +6.0] |
| ppcl - standard | lexical | -0.3 pp [-2.1, +1.6] | +0.3 pp [-1.0, +1.8] |
| ppcl - standard | syntactic | +0.3 pp [-1.2, +1.8] | -0.1 pp [-1.3, +1.1] |
| ppcl - standard | discourse | -0.7 pp [-1.9, +0.4] | -0.3 pp [-1.3, +0.7] |
| standard - base | lexical | +0.5 pp [-2.1, +3.1] | +6.3 pp [+3.4, +9.1] |
| standard - base | syntactic | -1.1 pp [-2.8, +0.7] | +3.9 pp [+2.1, +5.7] |
| standard - base | discourse | +0.2 pp [-1.2, +1.7] | +3.8 pp [+2.0, +5.6] |

### Strong rewrites only (fallback rules excluded)

| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| base | lexical | 153 | 84.3% | 84.3% | 2.3% | 12.5% | 3.9% | 2.0% | +2.0 pp [-1.3, +5.2] |
| base | syntactic | 224 | 79.0% | 77.7% | 2.8% | 4.3% | 3.6% | 0.9% | +2.7 pp [+0.0, +5.8] |
| standard | lexical | 153 | 92.2% | 92.2% | 0.7% | 8.3% | 2.0% | 1.3% | +0.7 pp [-1.3, +2.6] |
| standard | syntactic | 224 | 82.1% | 82.1% | 2.2% | 10.0% | 4.9% | 1.3% | +3.6 pp [+0.9, +6.7] |
| ppcl | lexical | 153 | 91.5% | 93.5% | 0.0% | 23.1% | 2.0% | 1.3% | +0.7 pp [-1.3, +3.3] |
| ppcl | syntactic | 224 | 82.1% | 81.2% | 2.2% | 5.0% | 4.0% | 2.2% | +1.8 pp [-0.9, +4.5] |
| ours | lexical | 153 | 90.8% | 90.8% | 0.0% | 0.0% | 0.7% | 0.7% | +0.0 pp [+0.0, +0.0] |
| ours | syntactic | 224 | 83.5% | 82.6% | 2.1% | 5.4% | 4.0% | 3.1% | +0.9 pp [-1.8, +3.6] |

**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.

| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |
|---|---|---|---|
| ours - standard | lexical | -0.7 pp [-2.6, +1.3] | -1.3 pp [-3.9, +1.3] |
| ours - standard | syntactic | -2.7 pp [-6.2, +0.4] | +0.4 pp [-1.3, +2.7] |
| ours - ppcl | lexical | -0.7 pp [-3.3, +1.3] | -2.6 pp [-5.2, -0.7] |
| ours - ppcl | syntactic | -0.9 pp [-4.9, +2.7] | +1.3 pp [-1.8, +4.5] |
| ours - base | lexical | -2.0 pp [-5.2, +1.3] | +6.5 pp [+1.3, +12.4] |
| ours - base | syntactic | -1.8 pp [-5.4, +1.3] | +4.9 pp [+1.3, +8.9] |
| ppcl - standard | lexical | +0.0 pp [-2.6, +2.6] | +1.3 pp [+0.0, +3.3] |
| ppcl - standard | syntactic | -1.8 pp [-4.9, +1.3] | -0.9 pp [-4.0, +2.2] |
| standard - base | lexical | -1.3 pp [-5.9, +3.3] | +7.8 pp [+3.3, +13.1] |
| standard - base | syntactic | +0.9 pp [-3.1, +4.5] | +4.5 pp [+0.9, +8.0] |

