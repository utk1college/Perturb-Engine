# MCQ revision results (test split)

Built by analyze.py from the per-question outputs. Definitions as in the paper; null = one doubled space.

## llama (1754 test questions)

Seeds used: Base -; Plain FT 42, 43, 44; Standard FT 42, 43, 44; NCCL 42, 43, 44; PPCL 42. Values with ± are mean ± sd across seeds.

### Main table

| version | view | n | seeds | acc original | acc rewrite | right->wrong | wrong->right | excess change (pp) |
|---|---|---|---|---|---|---|---|---|
| Base | lexical | 645 | 1 | 63.7 | 62.9 | 4.1 | 5.1 | +2.9 |
| Base | syntactic | 1648 | 1 | 56.3 | 57.1 | 5.2 | 8.5 | +6.3 |
| Base | discourse | 1754 | 1 | 56.7 | 58.3 | 6.0 | 11.5 | +9.9 |
| Plain FT | lexical | 645 | 3 | 76.3 ± 0.2 | 76.0 ± 0.2 | 2.2 ± 0.7 | 5.7 ± 0.8 | +2.1 ± 0.6 |
| Plain FT | syntactic | 1648 | 3 | 70.5 ± 0.3 | 70.3 ± 0.5 | 2.9 ± 0.5 | 6.4 ± 0.5 | +3.5 ± 0.2 |
| Plain FT | discourse | 1754 | 3 | 70.8 ± 0.4 | 70.2 ± 0.6 | 3.1 ± 0.9 | 5.3 ± 1.5 | +2.6 ± 1.2 |
| Standard FT | lexical | 645 | 3 | 77.0 ± 0.9 | 76.6 ± 0.9 | 2.1 ± 0.6 | 5.1 ± 2.2 | +1.8 ± 0.9 |
| Standard FT | syntactic | 1648 | 3 | 71.4 ± 0.7 | 71.2 ± 0.5 | 2.7 ± 0.4 | 5.9 ± 0.5 | +2.7 ± 0.2 |
| Standard FT | discourse | 1754 | 3 | 71.8 ± 0.7 | 71.3 ± 0.8 | 2.5 ± 0.1 | 4.7 ± 0.8 | +1.7 ± 0.8 |
| NCCL | lexical | 645 | 3 | 76.0 ± 0.4 | 75.7 ± 0.6 | 2.2 ± 0.5 | 5.8 ± 1.2 | +2.5 ± 0.6 |
| NCCL | syntactic | 1648 | 3 | 70.7 ± 0.2 | 70.3 ± 0.1 | 2.9 ± 0.2 | 5.7 ± 1.0 | +3.7 ± 0.3 |
| NCCL | discourse | 1754 | 3 | 71.0 ± 0.3 | 70.8 ± 0.6 | 2.5 ± 0.3 | 5.2 ± 1.1 | +2.8 ± 0.4 |
| PPCL | lexical | 645 | 1 | 76.6 | 76.6 | 1.8 | 6.0 | +2.3 |
| PPCL | syntactic | 1648 | 1 | 71.4 | 71.2 | 2.9 | 6.4 | +3.2 |
| PPCL | discourse | 1754 | 1 | 71.8 | 71.0 | 2.7 | 4.2 | +1.8 |

### A. Is the change beyond the null significant? (exact McNemar, changed-by-rewrite vs changed-by-null)

| version | view | seed | excess (pp) [95% CI] | b (rewrite only) | c (null only) | p | p Holm |
|---|---|---|---|---|---|---|---|
| Base | lexical | - | +2.9 [+1.1, +5.0] | 30 | 11 | 0.0043 | 0.039 |
| Base | syntactic | - | +6.3 [+4.9, +7.8] | 128 | 24 | 2.4e-18 | 7.5e-17 |
| Base | discourse | - | +9.9 [+8.2, +11.6] | 205 | 32 | 4.5e-32 | 1.5e-30 |
| Plain FT | lexical | 42 | +2.8 [+1.1, +4.5] | 26 | 8 | 0.0029 | 0.029 |
| Plain FT | lexical | 43 | +2.0 [+0.3, +3.7] | 22 | 9 | 0.029 | 0.19 |
| Plain FT | lexical | 44 | +1.6 [-0.3, +3.4] | 22 | 12 | 0.12 | 0.49 |
| Plain FT | syntactic | 42 | +3.3 [+2.1, +4.5] | 79 | 25 | 1.1e-07 | 2.5e-06 |
| Plain FT | syntactic | 43 | +3.8 [+2.5, +5.0] | 86 | 24 | 2.2e-09 | 5.8e-08 |
| Plain FT | syntactic | 44 | +3.6 [+2.3, +4.9] | 83 | 24 | 8.6e-09 | 2.1e-07 |
| Plain FT | discourse | 42 | +1.8 [+0.8, +2.8] | 55 | 24 | 0.00064 | 0.009 |
| Plain FT | discourse | 43 | +4.0 [+2.9, +5.1] | 86 | 16 | 9.1e-13 | 2.7e-11 |
| Plain FT | discourse | 44 | +2.2 [+1.2, +3.2] | 60 | 22 | 3.2e-05 | 0.00055 |
| Standard FT | lexical | 42 | +1.2 [-0.5, +2.8] | 18 | 10 | 0.18 | 0.53 |
| Standard FT | lexical | 43 | +2.8 [+1.1, +4.5] | 25 | 7 | 0.0021 | 0.025 |
| Standard FT | lexical | 44 | +1.4 [-0.5, +3.1] | 22 | 13 | 0.18 | 0.53 |
| Standard FT | syntactic | 42 | +2.7 [+1.6, +3.8] | 71 | 27 | 1e-05 | 0.00018 |
| Standard FT | syntactic | 43 | +2.5 [+1.5, +3.6] | 61 | 19 | 2.7e-06 | 5.2e-05 |
| Standard FT | syntactic | 44 | +3.0 [+1.8, +4.2] | 76 | 27 | 1.4e-06 | 3e-05 |
| Standard FT | discourse | 42 | +2.0 [+1.0, +3.0] | 62 | 27 | 0.00027 | 0.004 |
| Standard FT | discourse | 43 | +2.2 [+1.1, +3.3] | 68 | 29 | 9.3e-05 | 0.0015 |
| Standard FT | discourse | 44 | +0.7 [-0.2, +1.8] | 46 | 33 | 0.18 | 0.53 |
| NCCL | lexical | 42 | +2.8 [+0.9, +4.7] | 29 | 11 | 0.0064 | 0.051 |
| NCCL | lexical | 43 | +2.9 [+1.1, +4.8] | 28 | 9 | 0.0026 | 0.028 |
| NCCL | lexical | 44 | +1.9 [+0.3, +3.4] | 20 | 8 | 0.036 | 0.19 |
| NCCL | syntactic | 42 | +4.1 [+3.0, +5.2] | 79 | 12 | 3e-13 | 9.3e-12 |
| NCCL | syntactic | 43 | +3.4 [+2.3, +4.5] | 72 | 16 | 1.2e-09 | 3.3e-08 |
| NCCL | syntactic | 44 | +3.6 [+2.4, +4.7] | 78 | 19 | 1.2e-09 | 3.3e-08 |
| NCCL | discourse | 42 | +3.2 [+2.2, +4.3] | 74 | 17 | 1.2e-09 | 3.3e-08 |
| NCCL | discourse | 43 | +2.6 [+1.5, +3.5] | 62 | 17 | 3.6e-07 | 8.3e-06 |
| NCCL | discourse | 44 | +2.5 [+1.5, +3.5] | 64 | 20 | 1.6e-06 | 3.2e-05 |
| PPCL | lexical | 42 | +2.3 [+0.5, +4.2] | 28 | 13 | 0.028 | 0.19 |
| PPCL | syntactic | 42 | +3.2 [+1.9, +4.5] | 83 | 30 | 6.3e-07 | 1.4e-05 |
| PPCL | discourse | 42 | +1.8 [+0.7, +2.8] | 60 | 29 | 0.0013 | 0.017 |

### B. Version vs version on the same questions (per seed)

Rewrite acc / original acc: difference in percentage points, exact McNemar p (Holm within this table). Excess: paired difference with bootstrap 95% CI (negative = more stable than the second version).

| comparison | view | seed | rewrite acc diff | p | p Holm | original acc diff | p | excess diff [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Standard FT - Plain FT | lexical | 42 | +1.4 | 0.12 | 1 | +1.1 | 0.26 | -1.6 [-3.6, +0.5] |
| Standard FT - Plain FT | lexical | 43 | -0.2 | 1 | 1 | -0.6 | 0.54 | +0.8 [-1.2, +2.9] |
| Standard FT - Plain FT | lexical | 44 | +0.6 | 0.52 | 1 | +1.6 | 0.087 | -0.2 [-2.5, +2.0] |
| Standard FT - Plain FT | syntactic | 42 | +0.7 | 0.31 | 1 | +1.3 | 0.026 | -0.6 [-2.1, +0.8] |
| Standard FT - Plain FT | syntactic | 43 | +0.7 | 0.2 | 1 | +0.5 | 0.41 | -1.2 [-2.7, +0.3] |
| Standard FT - Plain FT | syntactic | 44 | +1.0 | 0.089 | 1 | +0.8 | 0.19 | -0.6 [-2.1, +0.8] |
| Standard FT - Plain FT | discourse | 42 | +1.2 | 0.038 | 0.94 | +1.2 | 0.04 | +0.2 [-1.1, +1.5] |
| Standard FT - Plain FT | discourse | 43 | +0.9 | 0.081 | 1 | +0.6 | 0.27 | -1.8 [-3.1, -0.4] |
| Standard FT - Plain FT | discourse | 44 | +1.3 | 0.03 | 0.8 | +1.0 | 0.089 | -1.4 [-2.7, -0.1] |
| NCCL - Plain FT | lexical | 42 | +0.2 | 1 | 1 | +0.2 | 1 | +0.0 [-2.3, +2.2] |
| NCCL - Plain FT | lexical | 43 | -0.8 | 0.4 | 1 | -0.8 | 0.47 | +0.9 [-1.2, +3.1] |
| NCCL - Plain FT | lexical | 44 | -0.2 | 1 | 1 | -0.3 | 0.85 | +0.3 [-1.9, +2.3] |
| NCCL - Plain FT | syntactic | 42 | -0.5 | 0.49 | 1 | -0.1 | 1 | +0.8 [-0.7, +2.3] |
| NCCL - Plain FT | syntactic | 43 | +0.5 | 0.39 | 1 | +0.4 | 0.51 | -0.4 [-1.9, +1.2] |
| NCCL - Plain FT | syntactic | 44 | +0.0 | 1 | 1 | +0.1 | 0.92 | +0.0 [-1.6, +1.5] |
| NCCL - Plain FT | discourse | 42 | +0.5 | 0.47 | 1 | -0.1 | 0.93 | +1.5 [+0.1, +2.9] |
| NCCL - Plain FT | discourse | 43 | +0.6 | 0.28 | 1 | +0.3 | 0.6 | -1.4 [-2.7, -0.1] |
| NCCL - Plain FT | discourse | 44 | +0.5 | 0.44 | 1 | +0.3 | 0.62 | +0.3 [-0.9, +1.6] |
| NCCL - Standard FT | lexical | 42 | -1.2 | 0.24 | 1 | -0.9 | 0.33 | +1.6 [-0.8, +3.9] |
| NCCL - Standard FT | lexical | 43 | -0.6 | 0.48 | 1 | -0.2 | 1 | +0.2 [-1.6, +1.9] |
| NCCL - Standard FT | lexical | 44 | -0.8 | 0.44 | 1 | -1.9 | 0.023 | +0.5 [-2.0, +3.1] |
| NCCL - Standard FT | syntactic | 42 | -1.2 | 0.035 | 0.92 | -1.4 | 0.018 | +1.4 [-0.1, +2.8] |
| NCCL - Standard FT | syntactic | 43 | -0.2 | 0.81 | 1 | -0.1 | 1 | +0.8 [-0.5, +2.1] |
| NCCL - Standard FT | syntactic | 44 | -1.0 | 0.089 | 1 | -0.7 | 0.28 | +0.6 [-1.0, +2.2] |
| NCCL - Standard FT | discourse | 42 | -0.7 | 0.25 | 1 | -1.3 | 0.021 | +1.3 [-0.1, +2.6] |
| NCCL - Standard FT | discourse | 43 | -0.3 | 0.6 | 1 | -0.3 | 0.62 | +0.3 [-1.1, +1.7] |
| NCCL - Standard FT | discourse | 44 | -0.7 | 0.23 | 1 | -0.6 | 0.28 | +1.8 [+0.4, +3.0] |
| Plain FT - Base | lexical | 42 | +13.2 | 6.2e-13 | 2.1e-11 | +12.6 | 3.4e-11 | -0.2 [-2.6, +2.3] |
| Plain FT - Base | lexical | 43 | +12.9 | 1e-12 | 3.4e-11 | +12.9 | 3.5e-12 | -0.9 [-3.6, +1.7] |
| Plain FT - Base | lexical | 44 | +13.0 | 2.2e-12 | 7e-11 | +12.4 | 2.7e-11 | -1.4 [-4.0, +1.2] |
| Plain FT - Base | syntactic | 42 | +13.8 | 9e-28 | 4.4e-26 | +14.3 | 4.5e-29 | -3.0 [-4.9, -1.2] |
| Plain FT - Base | syntactic | 43 | +12.8 | 3.8e-25 | 1.5e-23 | +13.8 | 5.7e-29 | -2.5 [-4.5, -0.6] |
| Plain FT - Base | syntactic | 44 | +13.1 | 1.6e-26 | 7e-25 | +14.5 | 3.6e-31 | -2.7 [-4.6, -0.8] |
| Plain FT - Base | discourse | 42 | +12.5 | 4.1e-27 | 2e-25 | +14.4 | 1.4e-31 | -8.1 [-10.0, -6.2] |
| Plain FT - Base | discourse | 43 | +11.3 | 1.3e-23 | 5e-22 | +13.7 | 2.4e-30 | -5.9 [-7.8, -3.9] |
| Plain FT - Base | discourse | 44 | +12.0 | 7.7e-26 | 3.2e-24 | +14.3 | 1.6e-32 | -7.7 [-9.6, -5.8] |
| Standard FT - Base | lexical | 42 | +14.6 | 2.2e-14 | 7.8e-13 | +13.6 | 1.6e-12 | -1.7 [-4.2, +0.6] |
| Standard FT - Base | lexical | 43 | +12.7 | 5.4e-12 | 1.6e-10 | +12.2 | 3e-11 | -0.2 [-2.6, +2.2] |
| Standard FT - Base | lexical | 44 | +13.6 | 5.3e-13 | 1.8e-11 | +14.0 | 9.2e-14 | -1.6 [-4.0, +0.9] |
| Standard FT - Base | syntactic | 42 | +14.5 | 6.9e-30 | 3.5e-28 | +15.7 | 1.1e-33 | -3.6 [-5.5, -1.8] |
| Standard FT - Base | syntactic | 43 | +13.5 | 4.7e-28 | 2.3e-26 | +14.3 | 9.5e-31 | -3.8 [-5.6, -2.0] |
| Standard FT - Base | syntactic | 44 | +14.1 | 1.7e-30 | 9.1e-29 | +15.3 | 5.9e-34 | -3.3 [-5.2, -1.5] |
| Standard FT - Base | discourse | 42 | +13.7 | 5.9e-31 | 3.2e-29 | +15.6 | 6.3e-36 | -7.9 [-10.0, -6.0] |
| Standard FT - Base | discourse | 43 | +12.2 | 3.6e-26 | 1.5e-24 | +14.3 | 5.6e-33 | -7.6 [-9.6, -5.8] |
| Standard FT - Base | discourse | 44 | +13.2 | 6.6e-31 | 3.5e-29 | +15.3 | 2.1e-36 | -9.1 [-11.1, -7.1] |
| NCCL - Base | lexical | 42 | +13.3 | 3.9e-12 | 1.2e-10 | +12.7 | 5.7e-11 | -0.2 [-2.9, +2.5] |
| NCCL - Base | lexical | 43 | +12.1 | 2.3e-11 | 6.3e-10 | +12.1 | 6.4e-11 | +0.0 [-2.5, +2.3] |
| NCCL - Base | lexical | 44 | +12.9 | 7.2e-12 | 2.1e-10 | +12.1 | 1.7e-10 | -1.1 [-3.6, +1.4] |
| NCCL - Base | syntactic | 42 | +13.3 | 3.5e-24 | 1.3e-22 | +14.3 | 2e-27 | -2.2 [-4.0, -0.4] |
| NCCL - Base | syntactic | 43 | +13.3 | 9.9e-27 | 4.5e-25 | +14.3 | 7.3e-31 | -2.9 [-4.7, -1.0] |
| NCCL - Base | syntactic | 44 | +13.1 | 1.5e-25 | 6.3e-24 | +14.6 | 1.1e-30 | -2.7 [-4.6, -0.8] |
| NCCL - Base | discourse | 42 | +13.1 | 4.3e-27 | 2e-25 | +14.3 | 1.1e-29 | -6.6 [-8.6, -4.6] |
| NCCL - Base | discourse | 43 | +11.9 | 3.7e-25 | 1.5e-23 | +14.0 | 2.5e-32 | -7.3 [-9.2, -5.4] |
| NCCL - Base | discourse | 44 | +12.5 | 6.2e-27 | 2.8e-25 | +14.7 | 4.6e-33 | -7.4 [-9.3, -5.4] |

### Seed summary (difference averaged over seeds; sign agreement across seeds)

| comparison | view | seeds | rewrite acc diff | excess diff | R->W diff | seeds with lower excess |
|---|---|---|---|---|---|---|
| Standard FT - Plain FT | lexical | 3 | +0.6 ± 0.8 | -0.3 ± 1.2 | -0.1 ± 0.4 | 2/3 |
| Standard FT - Plain FT | syntactic | 3 | +0.8 ± 0.2 | -0.8 ± 0.4 | -0.2 ± 0.8 | 3/3 |
| Standard FT - Plain FT | discourse | 3 | +1.1 ± 0.2 | -1.0 ± 1.1 | -0.6 ± 0.9 | 2/3 |
| NCCL - Plain FT | lexical | 3 | -0.3 ± 0.5 | +0.4 ± 0.5 | +0.0 ± 0.5 | 0/3 |
| NCCL - Plain FT | syntactic | 3 | +0.0 ± 0.5 | +0.1 ± 0.6 | -0.1 ± 0.3 | 1/3 |
| NCCL - Plain FT | discourse | 3 | +0.6 ± 0.1 | +0.1 ± 1.5 | -0.5 ± 0.7 | 1/3 |
| NCCL - Standard FT | lexical | 3 | -0.9 ± 0.3 | +0.7 ± 0.7 | +0.2 ± 0.8 | 0/3 |
| NCCL - Standard FT | syntactic | 3 | -0.8 ± 0.6 | +1.0 ± 0.4 | +0.2 ± 0.6 | 0/3 |
| NCCL - Standard FT | discourse | 3 | -0.6 ± 0.2 | +1.1 ± 0.7 | +0.1 ± 0.4 | 0/3 |

## qwen (1754 test questions)

Seeds used: Base -; Plain FT 42, 43; Standard FT 42, 43, 44; NCCL 42, 43; PPCL 42. Values with ± are mean ± sd across seeds.

### Main table

| version | view | n | seeds | acc original | acc rewrite | right->wrong | wrong->right | excess change (pp) |
|---|---|---|---|---|---|---|---|---|
| Base | lexical | 645 | 1 | 78.6 | 78.4 | 1.2 | 3.6 | +0.0 |
| Base | syntactic | 1648 | 1 | 75.9 | 75.4 | 2.4 | 5.3 | +1.3 |
| Base | discourse | 1754 | 1 | 76.0 | 74.3 | 3.5 | 4.0 | +2.0 |
| Plain FT | lexical | 645 | 2 | 82.6 ± 0.1 | 82.2 ± 0.5 | 1.3 ± 1.1 | 4.4 ± 2.5 | +0.5 ± 1.2 |
| Plain FT | syntactic | 1648 | 2 | 78.3 ± 0.8 | 77.2 ± 0.4 | 2.9 ± 0.4 | 5.3 ± 0.2 | +1.8 ± 0.1 |
| Plain FT | discourse | 1754 | 2 | 78.3 ± 0.7 | 77.5 ± 1.0 | 2.3 ± 0.2 | 4.6 ± 0.7 | +1.3 ± 0.1 |
| Standard FT | lexical | 645 | 3 | 82.4 ± 0.7 | 82.3 ± 0.4 | 1.0 ± 0.4 | 4.1 ± 1.3 | +0.0 ± 0.5 |
| Standard FT | syntactic | 1648 | 3 | 78.1 ± 0.3 | 77.4 ± 0.2 | 2.5 ± 0.4 | 5.8 ± 1.0 | +2.0 ± 0.7 |
| Standard FT | discourse | 1754 | 3 | 78.2 ± 0.2 | 77.9 ± 0.5 | 1.8 ± 0.4 | 5.3 ± 0.8 | +1.3 ± 0.8 |
| NCCL | lexical | 645 | 2 | 81.9 ± 0.3 | 82.2 ± 0.4 | 0.9 ± 0.5 | 5.6 ± 1.7 | +0.4 ± 0.3 |
| NCCL | syntactic | 1648 | 2 | 78.1 ± 0.2 | 76.9 ± 0.5 | 2.8 ± 0.3 | 4.6 ± 0.2 | +2.0 ± 0.7 |
| NCCL | discourse | 1754 | 2 | 78.2 ± 0.2 | 77.9 ± 0.4 | 1.7 ± 0.1 | 5.1 ± 0.6 | +1.1 ± 0.5 |
| PPCL | lexical | 645 | 1 | 82.5 | 82.3 | 0.8 | 2.7 | +0.0 |
| PPCL | syntactic | 1648 | 1 | 78.1 | 78.0 | 1.4 | 4.4 | +1.0 |
| PPCL | discourse | 1754 | 1 | 78.2 | 78.1 | 1.6 | 5.2 | +1.0 |

### A. Is the change beyond the null significant? (exact McNemar, changed-by-rewrite vs changed-by-null)

| version | view | seed | excess (pp) [95% CI] | b (rewrite only) | c (null only) | p | p Holm |
|---|---|---|---|---|---|---|---|
| Base | lexical | - | +0.0 [-1.1, +1.1] | 7 | 7 | 1 | 1 |
| Base | syntactic | - | +1.3 [+0.4, +2.2] | 45 | 24 | 0.015 | 0.23 |
| Base | discourse | - | +2.0 [+1.0, +3.1] | 59 | 24 | 0.00015 | 0.0037 |
| Plain FT | lexical | 42 | +1.4 [+0.0, +2.9] | 16 | 7 | 0.093 | 1 |
| Plain FT | lexical | 43 | -0.3 [-1.6, +0.9] | 8 | 10 | 0.81 | 1 |
| Plain FT | syntactic | 42 | +1.8 [+0.8, +2.8] | 51 | 21 | 0.00053 | 0.012 |
| Plain FT | syntactic | 43 | +1.7 [+0.7, +2.7] | 48 | 20 | 0.00091 | 0.019 |
| Plain FT | discourse | 42 | +1.3 [+0.5, +2.2] | 44 | 21 | 0.0059 | 0.1 |
| Plain FT | discourse | 43 | +1.2 [+0.2, +2.2] | 51 | 30 | 0.026 | 0.36 |
| Standard FT | lexical | 42 | -0.5 [-1.9, +0.9] | 8 | 11 | 0.65 | 1 |
| Standard FT | lexical | 43 | +0.0 [-1.1, +1.1] | 7 | 7 | 1 | 1 |
| Standard FT | lexical | 44 | +0.5 [-0.9, +1.9] | 12 | 9 | 0.66 | 1 |
| Standard FT | syntactic | 42 | +1.4 [+0.4, +2.4] | 46 | 23 | 0.0076 | 0.12 |
| Standard FT | syntactic | 43 | +1.9 [+1.0, +3.0] | 51 | 19 | 0.00017 | 0.0038 |
| Standard FT | syntactic | 44 | +2.7 [+1.7, +3.8] | 63 | 18 | 5.2e-07 | 1.4e-05 |
| Standard FT | discourse | 42 | +0.4 [-0.5, +1.4] | 35 | 28 | 0.45 | 1 |
| Standard FT | discourse | 43 | +1.9 [+1.0, +2.8] | 48 | 15 | 3.8e-05 | 0.00094 |
| Standard FT | discourse | 44 | +1.5 [+0.6, +2.3] | 47 | 21 | 0.0022 | 0.044 |
| NCCL | lexical | 42 | +0.2 [-1.4, +1.6] | 13 | 12 | 1 | 1 |
| NCCL | lexical | 43 | +0.6 [-0.5, +1.9] | 10 | 6 | 0.45 | 1 |
| NCCL | syntactic | 42 | +1.5 [+0.5, +2.4] | 46 | 22 | 0.0049 | 0.088 |
| NCCL | syntactic | 43 | +2.5 [+1.5, +3.5] | 58 | 17 | 2.2e-06 | 5.7e-05 |
| NCCL | discourse | 42 | +0.7 [-0.2, +1.5] | 34 | 22 | 0.14 | 1 |
| NCCL | discourse | 43 | +1.4 [+0.6, +2.3] | 45 | 20 | 0.0026 | 0.05 |
| PPCL | lexical | 42 | +0.0 [-1.2, +1.2] | 9 | 9 | 1 | 1 |
| PPCL | syntactic | 42 | +1.0 [+0.1, +2.0] | 42 | 25 | 0.05 | 0.6 |
| PPCL | discourse | 42 | +1.0 [+0.1, +2.0] | 42 | 24 | 0.036 | 0.46 |

### B. Version vs version on the same questions (per seed)

Rewrite acc / original acc: difference in percentage points, exact McNemar p (Holm within this table). Excess: paired difference with bootstrap 95% CI (negative = more stable than the second version).

| comparison | view | seed | rewrite acc diff | p | p Holm | original acc diff | p | excess diff [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Standard FT - Plain FT | lexical | 42 | +0.3 | 0.8 | 1 | -0.8 | 0.38 | -1.9 [-3.9, +0.0] |
| Standard FT - Plain FT | lexical | 43 | -0.6 | 0.5 | 1 | -0.2 | 1 | +0.3 [-1.2, +2.0] |
| Standard FT - Plain FT | syntactic | 42 | +0.1 | 1 | 1 | -0.7 | 0.21 | -0.4 [-1.7, +0.9] |
| Standard FT - Plain FT | syntactic | 43 | +0.3 | 0.63 | 1 | +0.1 | 1 | +0.2 [-0.9, +1.5] |
| Standard FT - Plain FT | discourse | 42 | +0.3 | 0.58 | 1 | -0.6 | 0.27 | -0.9 [-2.1, +0.3] |
| Standard FT - Plain FT | discourse | 43 | +0.7 | 0.1 | 1 | +0.2 | 0.8 | +0.7 [-0.6, +2.0] |
| NCCL - Plain FT | lexical | 42 | +0.0 | 1 | 1 | -0.8 | 0.3 | -1.2 [-3.3, +0.8] |
| NCCL - Plain FT | lexical | 43 | -0.2 | 1 | 1 | -0.5 | 0.68 | +0.9 [-0.9, +2.9] |
| NCCL - Plain FT | syntactic | 42 | -0.2 | 0.78 | 1 | -0.6 | 0.23 | -0.4 [-1.5, +0.8] |
| NCCL - Plain FT | syntactic | 43 | -0.4 | 0.53 | 1 | +0.2 | 0.71 | +0.8 [-0.5, +2.0] |
| NCCL - Plain FT | discourse | 42 | +0.0 | 1 | 1 | -0.5 | 0.36 | -0.6 [-1.8, +0.6] |
| NCCL - Plain FT | discourse | 43 | +0.9 | 0.077 | 1 | +0.2 | 0.71 | +0.2 [-1.1, +1.6] |
| NCCL - Standard FT | lexical | 42 | -0.3 | 0.75 | 1 | +0.0 | 1 | +0.6 [-1.2, +2.5] |
| NCCL - Standard FT | lexical | 43 | +0.5 | 0.61 | 1 | -0.3 | 0.79 | +0.6 [-0.8, +2.2] |
| NCCL - Standard FT | syntactic | 42 | -0.2 | 0.63 | 1 | +0.1 | 1 | +0.1 [-1.1, +1.2] |
| NCCL - Standard FT | syntactic | 43 | -0.7 | 0.16 | 1 | +0.2 | 0.79 | +0.5 [-0.7, +1.8] |
| NCCL - Standard FT | discourse | 42 | -0.3 | 0.51 | 1 | +0.1 | 0.87 | +0.3 [-0.8, +1.3] |
| NCCL - Standard FT | discourse | 43 | +0.1 | 0.89 | 1 | +0.1 | 1 | -0.5 [-1.5, +0.6] |
| Plain FT - Base | lexical | 42 | +3.4 | 0.0071 | 0.18 | +3.9 | 0.0015 | +1.4 [-0.5, +3.3] |
| Plain FT - Base | lexical | 43 | +4.2 | 0.00036 | 0.011 | +4.0 | 0.00041 | -0.3 [-2.0, +1.2] |
| Plain FT - Base | syntactic | 42 | +2.1 | 0.0095 | 0.22 | +3.0 | 0.00017 | +0.5 [-0.8, +1.9] |
| Plain FT - Base | syntactic | 43 | +1.6 | 0.041 | 0.82 | +1.8 | 0.018 | +0.4 [-0.9, +1.7] |
| Plain FT - Base | discourse | 42 | +3.9 | 6.6e-07 | 2.4e-05 | +2.8 | 0.00031 | -0.7 [-2.1, +0.6] |
| Plain FT - Base | discourse | 43 | +2.5 | 0.0014 | 0.041 | +1.8 | 0.019 | -0.8 [-2.3, +0.7] |
| Standard FT - Base | lexical | 42 | +3.7 | 0.0018 | 0.053 | +3.1 | 0.012 | -0.5 [-2.2, +1.2] |
| Standard FT - Base | lexical | 43 | +3.6 | 0.0032 | 0.09 | +3.9 | 0.0013 | +0.0 [-1.6, +1.6] |
| Standard FT - Base | lexical | 44 | +4.3 | 0.00031 | 0.01 | +4.5 | 0.00011 | +0.5 [-1.4, +2.3] |
| Standard FT - Base | syntactic | 42 | +2.2 | 0.0071 | 0.18 | +2.3 | 0.0039 | +0.1 [-1.2, +1.5] |
| Standard FT - Base | syntactic | 43 | +1.9 | 0.019 | 0.4 | +1.9 | 0.018 | +0.7 [-0.5, +1.9] |
| Standard FT - Base | syntactic | 44 | +2.2 | 0.0074 | 0.18 | +2.5 | 0.0016 | +1.5 [+0.1, +2.9] |
| Standard FT - Base | discourse | 42 | +4.2 | 1.5e-07 | 6e-06 | +2.2 | 0.0046 | -1.6 [-3.0, -0.3] |
| Standard FT - Base | discourse | 43 | +3.2 | 2.5e-05 | 0.00086 | +1.9 | 0.012 | -0.1 [-1.5, +1.2] |
| Standard FT - Base | discourse | 44 | +3.4 | 1.1e-05 | 0.00039 | +2.3 | 0.0027 | -0.5 [-2.0, +0.9] |
| NCCL - Base | lexical | 42 | +3.4 | 0.0062 | 0.17 | +3.1 | 0.0091 | +0.2 [-1.7, +1.9] |
| NCCL - Base | lexical | 43 | +4.0 | 0.00069 | 0.021 | +3.6 | 0.0038 | +0.6 [-0.9, +2.3] |
| NCCL - Base | syntactic | 42 | +1.9 | 0.017 | 0.36 | +2.4 | 0.0023 | +0.2 [-1.2, +1.5] |
| NCCL - Base | syntactic | 43 | +1.2 | 0.15 | 1 | +2.1 | 0.011 | +1.2 [-0.1, +2.5] |
| NCCL - Base | discourse | 42 | +3.9 | 5.7e-07 | 2.2e-05 | +2.3 | 0.0021 | -1.3 [-2.6, -0.1] |
| NCCL - Base | discourse | 43 | +3.4 | 3.2e-05 | 0.0011 | +2.0 | 0.011 | -0.6 [-1.9, +0.8] |

### Seed summary (difference averaged over seeds; sign agreement across seeds)

| comparison | view | seeds | rewrite acc diff | excess diff | R->W diff | seeds with lower excess |
|---|---|---|---|---|---|---|
| Standard FT - Plain FT | lexical | 2 | -0.2 ± 0.7 | -0.8 ± 1.5 | -0.5 ± 1.5 | 1/2 |
| Standard FT - Plain FT | syntactic | 2 | +0.2 ± 0.2 | -0.1 ± 0.5 | -0.6 ± 0.3 | 1/2 |
| Standard FT - Plain FT | discourse | 2 | +0.5 ± 0.3 | -0.1 ± 1.1 | -0.6 ± 0.3 | 1/2 |
| NCCL - Plain FT | lexical | 2 | -0.1 ± 0.1 | -0.2 ± 1.5 | -0.4 ± 0.5 | 1/2 |
| NCCL - Plain FT | syntactic | 2 | -0.3 ± 0.1 | +0.2 ± 0.8 | -0.1 ± 0.7 | 1/2 |
| NCCL - Plain FT | discourse | 2 | +0.4 ± 0.6 | -0.2 ± 0.6 | -0.5 ± 0.2 | 1/2 |
| NCCL - Standard FT | lexical | 2 | +0.1 ± 0.5 | +0.6 ± 0.0 | +0.1 ± 0.9 | 0/2 |
| NCCL - Standard FT | syntactic | 2 | -0.5 ± 0.3 | +0.3 ± 0.3 | +0.5 ± 0.4 | 0/2 |
| NCCL - Standard FT | discourse | 2 | -0.1 ± 0.3 | -0.1 ± 0.5 | +0.0 ± 0.5 | 1/2 |

## Larger open model, evaluation only: qwen32 (1754 questions)

| view | n | acc original | acc rewrite | right->wrong | wrong->right | excess (pp) [95% CI] | McNemar p |
|---|---|---|---|---|---|---|---|
| lexical | 645 | 86.8 | 87.6 | 0.5 | 9.4 | +0.5 [-0.6, +1.7] | 0.61 |
| syntactic | 1648 | 83.8 | 83.6 | 1.3 | 5.6 | +0.4 [-0.5, +1.1] | 0.45 |
| discourse | 1754 | 83.8 | 84.2 | 1.0 | 7.7 | +0.6 [-0.2, +1.3] | 0.18 |

## Environment check

Identical base predictions vs the archived seed-42 run: llama 100.0%, qwen 100.0%

