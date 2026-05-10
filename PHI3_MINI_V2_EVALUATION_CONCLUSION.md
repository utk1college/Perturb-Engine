# Phi-3 Mini V2 Evaluation Conclusion

## Scope

This note summarizes the completed evaluation for:

- Model: `Microsoft Phi-3 Mini (3.8B) Instruct`
- Model ID: `phi3-mini`
- Dataset: `cais/mmlu`
- Split: `test`
- Dataset Version: `v2`
- Sample size: `500`
- Sampling: stratified across 18 MMLU subjects
- Decoding: deterministic, `temperature = 0.0`
- Maximum generated tokens: `64`

In this v2 run, we compared model answers on original prompts against three perturbation axes: lexical, syntactic, and pragmatic.

## Catastrophic Failure Observation

The results for Phi-3 Mini indicate a catastrophic failure during the inference or answer extraction phase.

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 0 | 500 | 0.0000 |
| Lexical | 0 | 500 | 0.0000 |
| Syntactic | 0 | 500 | 0.0000 |
| Pragmatic | 0 | 500 | 0.0000 |

The model achieved an exact **0.0% accuracy** across all original prompts and all perturbed prompts. 

Simultaneously, the consistency rate across all axes is recorded as **1.0 (100%)**. 

| Axis | Consistency Rate | Correct to Wrong Flip Rate |
|---|---:|---:|
| Lexical | 1.0000 | 0.0 |
| Syntactic | 1.0000 | 0.0 |
| Pragmatic | 1.0000 | 0.0 |

Because the accuracy is 0 and the consistency is 100%, it is almost certain that the model continuously generated an identical, invalid response (e.g., failing to output A, B, C, or D in the expected format) across every single question in the dataset. This triggers the answer extraction logic to mark the answer as `INVALID`, which results in 0 correctness but perfect 100% "consistency" (since `INVALID` always matches `INVALID`).

## Root Cause Possibilities

This failure is not indicative of the model's actual reasoning capability, but rather a pipeline integration failure. Probable causes include:

1. **Prompt Formatting:** Phi-3 models require highly specific chat template formatting (`<|user|>\n...<|end|>\n<|assistant|>`). If the MMLU script fed raw text without applying the expected instruction template, the model may have refused to answer or generated garbage.
2. **RoPE Scaling / Config Issues:** The `run_inference.py` script specifically mentions having to patch Phi-3's `rope_scaling` configuration to prevent crashing. It is possible the model loaded but was irreparably degraded by the patch, causing incoherent output.
3. **Generation Parameters:** The `MAX_NEW_TOKENS=64` or `temperature=0.0` might interact poorly with Phi-3's generation defaults, causing an immediate EOS or padding loop.

## What Can Be Concluded

No conclusions regarding the robustness of Phi-3 Mini to lexical, syntactic, or pragmatic perturbations can be drawn from this V2 run. 

## Final Conclusion

> The V2 evaluation for Phi-3 Mini suffered a catastrophic formatting or generation failure, resulting in 0% accuracy and 100% invalid consistency. The inference pipeline (prompt templates or Hugging Face loading patches) must be explicitly debugged for the `microsoft/Phi-3-mini-4k-instruct` architecture before this model can be successfully benchmarked against Llama, Mistral, and Gemma.
