# Judge-free long-answer instability (S3)

Divergence between the answer to the original question and the answer to the null version or a rewrite, same model, same item. Excess = rewrite divergence - null divergence (positive = the rewrite changes the answer more than a meaningless change does). 95% bootstrap CI over items; sign test = items where the rewrite answer diverges more than the null answer vs less (ties dropped).

## llama

| measure | view | n | div vs null | div vs rewrite | excess [95% CI] | rewrite > null / < null | sign p |
|---|---|---|---|---|---|---|---|
| prefix | lexical | 1575 | 0.323 | 0.353 | +0.030 [+0.008, +0.053] | 517 / 456 | 5.4e-02 |
| prefix | syntactic | 1173 | 0.312 | 0.583 | +0.271 [+0.245, +0.295] | 695 / 195 | 1.8e-66 |
| prefix | discourse | 2679 | 0.314 | 0.725 | +0.411 [+0.394, +0.427] | 1958 / 251 | 0.0e+00 |
| bigram | lexical | 1575 | 0.430 | 0.452 | +0.022 [+0.008, +0.035] | 833 / 699 | 6.7e-04 |
| bigram | syntactic | 1173 | 0.411 | 0.566 | +0.154 [+0.140, +0.169] | 858 / 306 | 5.3e-61 |
| bigram | discourse | 2679 | 0.409 | 0.606 | +0.197 [+0.187, +0.206] | 2137 / 529 | 1.0e-227 |
- llama null: n = 2679, answer identical to the original-question answer 6.8%, median shared opening words 44
- llama lexical: n = 1575, answer identical to the original-question answer 4.1%, median shared opening words 38
- llama syntactic: n = 1173, answer identical to the original-question answer 0.8%, median shared opening words 16
- llama discourse: n = 2679, answer identical to the original-question answer 0.5%, median shared opening words 7

## qwen

| measure | view | n | div vs null | div vs rewrite | excess [95% CI] | rewrite > null / < null | sign p |
|---|---|---|---|---|---|---|---|
| prefix | lexical | 1575 | 0.363 | 0.391 | +0.028 [+0.006, +0.050] | 548 / 471 | 1.7e-02 |
| prefix | syntactic | 1173 | 0.366 | 0.603 | +0.236 [+0.211, +0.262] | 668 / 205 | 6.4e-58 |
| prefix | discourse | 2679 | 0.367 | 0.719 | +0.352 [+0.337, +0.369] | 1878 / 298 | 1.4e-279 |
| bigram | lexical | 1575 | 0.517 | 0.522 | +0.006 [-0.004, +0.016] | 814 / 750 | 1.1e-01 |
| bigram | syntactic | 1173 | 0.502 | 0.608 | +0.107 [+0.095, +0.118] | 831 / 340 | 6.6e-48 |
| bigram | discourse | 2679 | 0.495 | 0.626 | +0.131 [+0.124, +0.138] | 2045 / 627 | 4.2e-174 |
- qwen null: n = 2679, answer identical to the original-question answer 1.2%, median shared opening words 36
- qwen lexical: n = 1575, answer identical to the original-question answer 1.3%, median shared opening words 32
- qwen syntactic: n = 1173, answer identical to the original-question answer 0.0%, median shared opening words 15
- qwen discourse: n = 2679, answer identical to the original-question answer 0.1%, median shared opening words 8

