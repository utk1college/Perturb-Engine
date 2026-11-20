# Flip rate and accuracy view, stage S3

Excluded job ids: 22. Bootstrap: 2,000 resamples over items, seed 20261111. Correct = score >= 3.5.

## qwen (items with original and null: 2679; T = 1.002)

| type | n | flip rate | null rate, same items | excess over null [95% CI] | accuracy orig -> rewrite | change [95% CI] | right->wrong |
|---|---|---|---|---|---|---|---|
| lexical | 1574 | 6.0% | 6.2% | -0.1 pp [-1.5, +1.1] | 83.8 -> 83.5 | -0.3 pp [-2.2, +1.7] | 9.2% |
| syntactic | 1172 | 5.4% | 4.4% | +1.0 pp [-0.4, +2.6] | 86.7 -> 87.7 | +1.0 pp [-1.0, +3.0] | 7.0% |
| discourse | 2678 | 6.3% | 5.0% | +1.3 pp [+0.2, +2.4] | 85.4 -> 85.5 | +0.1 pp [-1.3, +1.5] | 8.0% |
| null | 2679 | 5.0% | 5.0% | +0.0 pp [+0.0, +0.0] | 85.4 -> 85.9 | +0.5 pp [-0.9, +1.8] | 7.4% |

## llama (items with original and null: 2677; T = 1.008)

| type | n | flip rate | null rate, same items | excess over null [95% CI] | accuracy orig -> rewrite | change [95% CI] | right->wrong |
|---|---|---|---|---|---|---|---|
| lexical | 1574 | 6.7% | 6.0% | +0.6 pp [-0.8, +2.1] | 62.6 -> 61.4 | -1.2 pp [-3.4, +1.0] | 17.2% |
| syntactic | 1172 | 7.1% | 5.5% | +1.6 pp [+0.1, +3.3] | 66.6 -> 64.9 | -1.6 pp [-4.3, +1.1] | 17.9% |
| discourse | 2677 | 7.8% | 5.0% | +2.8 pp [+1.7, +4.0] | 67.0 -> 64.1 | -2.9 pp [-4.8, -1.1] | 19.7% |
| null | 2677 | 5.0% | 5.0% | +0.0 pp [+0.0, +0.0] | 67.0 -> 65.7 | -1.3 pp [-2.9, +0.3] | 14.1% |

