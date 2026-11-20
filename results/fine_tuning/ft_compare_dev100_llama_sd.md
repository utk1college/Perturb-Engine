# Base vs fine-tuned, stage S2, items file lab_eval/subsets/S2_dev100.txt (100 items)

Correct = judge score >= 3.5. Exclusions applied: 22 job ids. Same items for every model of a family.

## llama - lexical (n = 68)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| llama | 3.623 | +0.006 [-0.158, +0.163] | 60.3 -> 63.2 | 17.1% | 33.3% | +0.060 [-0.100, +0.222] | +5.9 pp |
| llama_Bsd | 3.596 | +0.052 [-0.099, +0.201] | 58.8 -> 61.8 | 20.0% | 35.7% | +0.050 [-0.078, +0.177] | +0.0 pp |
| llama_Csd | 3.582 | +0.013 [-0.115, +0.141] | 55.9 -> 57.4 | 18.4% | 26.7% | +0.056 [-0.031, +0.156] | -1.5 pp |

## llama - syntactic (n = 53)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| llama | 3.693 | -0.060 [-0.231, +0.113] | 62.3 -> 56.6 | 27.3% | 30.0% | +0.201 [+0.079, +0.329] | -1.9 pp |
| llama_Bsd | 3.576 | +0.048 [-0.164, +0.239] | 54.7 -> 60.4 | 13.8% | 29.2% | +0.215 [+0.063, +0.373] | +1.9 pp |
| llama_Csd | 3.634 | -0.063 [-0.231, +0.097] | 60.4 -> 52.8 | 25.0% | 19.0% | +0.154 [+0.009, +0.288] | +3.8 pp |

## llama - discourse (n = 100)

| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |
|---|---|---|---|---|---|---|---|
| llama | 3.658 | -0.050 [-0.213, +0.109] | 64.0 -> 57.0 | 32.8% | 38.9% | +0.230 [+0.103, +0.360] | +2.0 pp |
| llama_Bsd | 3.614 | -0.112 [-0.267, +0.036] | 60.0 -> 57.0 | 31.7% | 40.0% | +0.251 [+0.133, +0.365] | +13.0 pp |
| llama_Csd | 3.613 | -0.035 [-0.173, +0.104] | 59.0 -> 55.0 | 35.6% | 41.5% | +0.208 [+0.098, +0.326] | +7.0 pp |
