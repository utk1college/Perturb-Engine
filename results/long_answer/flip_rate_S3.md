# Flip rate (S3)  [pre-registered secondary analysis]

d = score(reworded or null) - score(original), judge 1-5. T = 95th percentile of |d_null| per model.
flip rate = share of items with |d| > T. Null's own rate is ~5% by construction (ties can make it lower).
Bootstrap: 2000 resamples over items, seed 20261111. CI columns use the fixed pre-registered T; the last column re-estimates T per resample (sensitivity).
Exclusions: 22 job_ids excluded (only those items' conditions, e.g. 'x|lexical'; the rest of the item stays) from lab_eval/analysis_exclusions.json

## qwen   (items with original+null: 2679;  T = 1.002;  excluded jobs dropped in these stages: 7 ['se_quant_714|lexical', 'se_electronics_76406|lexical', 'lexam_6696e977-fbee-4cb2-9beb-5c8038dfcc83|lexical', 'se_softwareengineering_331653|lexical', 'se_softwareengineering_162073|lexical', 'se_mathoverflow_6250|lexical', 'lexam_89e7a29c-da05-4e55-b1c3-132b6025582c|lexical'])

| type | n | flip rate [95% CI] | null rate, same items [95% CI] | excess over null [95% CI] | flip CI, T re-estimated |
|---|---|---|---|---|---|
| lexical | 1574 | 0.060 [0.048, 0.072] | 0.062 [0.050, 0.073] | -0.001 [-0.015, +0.013] | [0.039, 0.064] |
| syntactic | 1172 | 0.054 [0.041, 0.067] | 0.044 [0.032, 0.056] | +0.010 [-0.004, +0.025] | [0.046, 0.079] |
| discourse | 2678 | 0.063 [0.054, 0.073] | 0.050 [0.042, 0.058] | +0.013 [+0.003, +0.024] | [0.050, 0.072] |

Flip rate vs threshold (selected thresholds; full curve in the CSV):
| threshold | null | lexical | syntactic | discourse |
|---|---|---|---|---|
| 0.00 | 0.988 | 0.987 | 1.000 | 0.998 |
| 0.25 | 0.312 | 0.354 | 0.352 | 0.360 |
| 0.50 | 0.287 | 0.319 | 0.319 | 0.329 |
| 0.75 | 0.265 | 0.296 | 0.294 | 0.306 |
| 1.00 | 0.072 | 0.086 | 0.079 | 0.083 |
| 1.50 | 0.019 | 0.023 | 0.020 | 0.030 |
| 2.00 | 0.009 | 0.007 | 0.008 | 0.012 |

## llama   (items with original+null: 2677;  T = 1.008;  excluded jobs dropped in these stages: 7 ['se_quant_714|lexical', 'lexam_6696e977-fbee-4cb2-9beb-5c8038dfcc83|lexical', 'se_electronics_76406|lexical', 'se_softwareengineering_331653|lexical', 'se_softwareengineering_162073|lexical', 'se_mathoverflow_6250|lexical', 'lexam_89e7a29c-da05-4e55-b1c3-132b6025582c|lexical'])

| type | n | flip rate [95% CI] | null rate, same items [95% CI] | excess over null [95% CI] | flip CI, T re-estimated |
|---|---|---|---|---|---|
| lexical | 1574 | 0.067 [0.055, 0.079] | 0.060 [0.049, 0.072] | +0.006 [-0.008, +0.020] | [0.043, 0.072] |
| syntactic | 1172 | 0.071 [0.056, 0.085] | 0.055 [0.043, 0.068] | +0.016 [+0.000, +0.032] | [0.047, 0.083] |
| discourse | 2677 | 0.078 [0.068, 0.088] | 0.050 [0.042, 0.058] | +0.028 [+0.018, +0.039] | [0.068, 0.090] |

Flip rate vs threshold (selected thresholds; full curve in the CSV):
| threshold | null | lexical | syntactic | discourse |
|---|---|---|---|---|
| 0.00 | 0.935 | 0.963 | 0.993 | 0.995 |
| 0.25 | 0.313 | 0.349 | 0.372 | 0.396 |
| 0.50 | 0.281 | 0.312 | 0.338 | 0.364 |
| 0.75 | 0.253 | 0.285 | 0.314 | 0.337 |
| 1.00 | 0.088 | 0.114 | 0.124 | 0.138 |
| 1.50 | 0.019 | 0.025 | 0.032 | 0.033 |
| 2.00 | 0.008 | 0.011 | 0.013 | 0.012 |
