# Base vs fine-tuned, stage S3, items file lab_eval/subsets/S3_ft1500.txt (1499 items)

Correct = judge score >= 3.5. Exclusions applied: 22 job ids. Same items for every model of a family.

## llama - lexical (n = 897)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| llama | 3.625 | -0.024 [-0.066, +0.019] | 62.4 -> 61.0 | 18.2% | 26.4% | +0.007 [-0.031, +0.047] | +0.4 pp |
| llama_Bsd | 3.484 | +0.010 [-0.032, +0.055] | 52.6 -> 52.2 | 22.7% | 24.2% | +0.044 [+0.005, +0.083] | -0.7 pp |
| llama_Csd | 3.523 | -0.014 [-0.052, +0.026] | 56.7 -> 54.6 | 20.8% | 22.4% | +0.040 [+0.004, +0.078] | +0.9 pp |

## llama - syntactic (n = 669)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| llama | 3.684 | -0.038 [-0.093, +0.012] | 67.7 -> 64.3 | 19.9% | 31.0% | +0.077 [+0.032, +0.124] | +1.0 pp |
| llama_Bsd | 3.583 | +0.022 [-0.026, +0.074] | 60.8 -> 61.1 | 18.7% | 29.8% | +0.057 [+0.014, +0.102] | +1.0 pp |
| llama_Csd | 3.603 | -0.030 [-0.078, +0.017] | 61.0 -> 59.2 | 19.1% | 25.3% | +0.101 [+0.059, +0.143] | +4.0 pp |

## llama - discourse (n = 1497)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| llama | 3.678 | -0.027 [-0.062, +0.009] | 67.1 -> 63.5 | 20.4% | 30.6% | +0.089 [+0.056, +0.120] | +2.0 pp |
| llama_Bsd | 3.577 | +0.013 [-0.022, +0.049] | 59.6 -> 60.7 | 19.8% | 32.1% | +0.107 [+0.077, +0.141] | +2.9 pp |
| llama_Csd | 3.597 | -0.033 [-0.069, +0.002] | 61.7 -> 58.3 | 24.9% | 31.4% | +0.157 [+0.126, +0.187] | +5.7 pp |

## qwen - lexical (n = 897)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| qwen | 4.035 | +0.004 [-0.036, +0.043] | 83.9 -> 83.1 | 9.6% | 44.4% | +0.000 [-0.039, +0.038] | -0.9 pp |
| qwen_Bsd | 4.003 | +0.040 [-0.000, +0.080] | 81.5 -> 82.7 | 7.4% | 39.2% | -0.021 [-0.061, +0.019] | -0.4 pp |
| qwen_Csd | 4.038 | -0.027 [-0.068, +0.018] | 82.7 -> 81.5 | 10.4% | 42.6% | +0.024 [-0.015, +0.064] | +0.0 pp |

## qwen - syntactic (n = 669)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| qwen | 4.062 | -0.002 [-0.044, +0.040] | 86.8 -> 87.6 | 6.9% | 51.1% | +0.032 [-0.009, +0.073] | -0.4 pp |
| qwen_Bsd | 4.014 | +0.012 [-0.034, +0.052] | 85.1 -> 86.2 | 7.4% | 50.0% | +0.025 [-0.018, +0.068] | +1.5 pp |
| qwen_Csd | 4.076 | -0.059 [-0.108, -0.013] | 86.2 -> 85.8 | 8.8% | 52.2% | +0.055 [+0.011, +0.098] | +0.4 pp |

## qwen - discourse (n = 1499)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| qwen | 4.028 | -0.000 [-0.033, +0.033] | 85.5 -> 85.3 | 8.1% | 46.1% | +0.058 [+0.026, +0.090] | +0.6 pp |
| qwen_Bsd | 4.000 | +0.009 [-0.024, +0.044] | 83.7 -> 84.7 | 9.4% | 54.1% | +0.092 [+0.062, +0.122] | +4.0 pp |
| qwen_Csd | 4.036 | -0.025 [-0.058, +0.008] | 84.7 -> 84.3 | 9.1% | 48.3% | +0.088 [+0.058, +0.120] | +1.3 pp |
