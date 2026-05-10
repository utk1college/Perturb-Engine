"""
Step 2: Run LLM Inference
===========================
Loads a local HuggingFace model and runs inference on the test suite
(original + all perturbed prompts). Saves raw model responses.

Usage:
    python benchmark/run_inference.py --model llama3.1-8b
    python benchmark/run_inference.py --model phi3-mini
    python benchmark/run_inference.py --model mistral-7b
    python benchmark/run_inference.py --model gemma-7b
    python benchmark/run_inference.py --model all

Output:
    benchmark/results/inference_results_{model_id}.json

Hardware:
    ⚠️  USE YOUR LAB SYSTEM (14-16 GB VRAM for 7B/8B models).
    Phi-3 Mini may work on an 8 GB GPU.
"""

import sys
import json
import time
import re
import argparse
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import (
    MODELS, TEST_SUITE_PATH, RESULTS_DIR,
    MAX_NEW_TOKENS, TEMPERATURE, INFERENCE_BATCH_SIZE,
    ANSWER_MAP, LETTER_TO_INDEX,
)


# ---------------------------------------------------------------------------
# Answer Extraction
# ---------------------------------------------------------------------------

def extract_answer_letter(response_text: str) -> str:
    """
    Extract the model's chosen answer letter (A/B/C/D) from its response.

    Strategy:
      1. Look for a standalone letter at the very start of the response.
      2. Look for patterns like "Answer: A", "The answer is B", "(C)", etc.
      3. Look for any standalone A/B/C/D in the response.
      4. Return "INVALID" if no answer is found.
    """
    text = response_text.strip()

    if not text:
        return "INVALID"

    # Strategy 1: First character is A/B/C/D (most common with greedy decoding)
    if text[0].upper() in "ABCD" and (len(text) == 1 or not text[1].isalpha()):
        return text[0].upper()

    # Strategy 2: Common patterns
    patterns = [
        r'\b(?:answer|choice|option)\s*(?:is|:)\s*\(?([A-D])\)?',  # "Answer is A", "Answer: B"
        r'\(([A-D])\)',                                              # "(A)", "(B)"
        r'\b([A-D])\)',                                              # "A)", "B)"
        r'^([A-D])\b',                                               # Starts with letter
        r'\b([A-D])\b',                                              # Any standalone letter
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    return "INVALID"


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_model(model_config: dict):
    """
    Load a HuggingFace model and tokenizer for text generation.

    Returns:
        (model, tokenizer) tuple ready for inference.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

    hf_id = model_config["hf_id"]
    print(f"\n🔄 Loading model: {model_config['name']}")
    print(f"   HF ID: {hf_id}")
    print(f"   Approx VRAM: {model_config['vram_gb']} GB")

    # Detect device
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        # PyTorch exposes this as total_memory on most versions.
        vram_total = props.total_memory / (1024**3)
        print(f"   GPU: {gpu_name} ({vram_total:.1f} GB)")
    else:
        device = "cpu"
        print("   ⚠️  No GPU detected. Running on CPU (VERY slow for 7B+ models).")

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)

    # Set pad token if missing (common for Llama/Mistral)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load and patch config for phi3-mini rope_scaling issue
    config = AutoConfig.from_pretrained(hf_id, trust_remote_code=True)
    if hasattr(config, 'model_type') and 'phi3' in config.model_type.lower():
        if hasattr(config, 'rope_scaling') and config.rope_scaling is not None:
            if isinstance(config.rope_scaling, dict) and 'type' not in config.rope_scaling:
                print("   🩹 Fixing invalid rope_scaling (adding 'type': 'longrope')")
                config.rope_scaling['type'] = 'longrope'

    # Load model — use float16 on GPU, float32 on CPU
    load_kwargs = {
        "config": config,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager",
    }

    if device == "cuda":
        load_kwargs["torch_dtype"] = torch.float16
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)

    # Post-load patch for persistent phi3-mini rope_scaling issue
    if "phi3" in model.config.model_type.lower():
        if hasattr(model.config, 'rope_scaling') and model.config.rope_scaling is not None:
            if isinstance(model.config.rope_scaling, dict):
                if 'type' not in model.config.rope_scaling or model.config.rope_scaling.get('type') == 'default':
                    print("   🩹 Fixing invalid rope_scaling after load (adding 'type': 'longrope')")
                    model.config.rope_scaling['type'] = 'longrope'

    model.eval()

    print(f"   ✅ Model loaded on {device}")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_single_inference(
    model, tokenizer, prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    model_id: str = "",
) -> str:
    """
    Run a single prompt through the model and return the generated text.
    """
    import torch

    is_chat_formatted = False
    if "phi3" in model_id.lower():
        messages = [{"role": "user", "content": prompt}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        is_chat_formatted = True

    # Tokenize
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
        padding=False,
        add_special_tokens=not is_chat_formatted,
    )
    # Move to model device
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Generate
    with torch.no_grad():
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature == 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature

        outputs = model.generate(**inputs, **gen_kwargs)

    # Decode only the new tokens (strip the prompt)
    input_len = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_len:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response.strip()


def run_inference_on_suite(
    model, tokenizer, test_suite: list, model_id: str,
) -> list:
    """
    Run inference on all questions in the test suite (original + perturbed).

    For each question, we run:
      1. Original prompt
      2. Lexical perturbation (if available)
      3. Syntactic perturbation (if available)
      4. Pragmatic perturbation (if available)
    """
    results = []
    total = len(test_suite)
    start_time = time.time()

    for idx, entry in enumerate(test_suite):
        result = {
            "id": entry["id"],
            "subject": entry["subject"],
            "answer_letter": entry["answer_letter"],
            "responses": {},
        }

        # --- Original ---
        try:
            raw = run_single_inference(model, tokenizer, entry["original_prompt"], model_id=model_id)
            extracted = extract_answer_letter(raw)
            result["responses"]["original"] = {
                "raw_response": raw,
                "extracted_answer": extracted,
                "correct": extracted == entry["answer_letter"],
            }
        except Exception as e:
            result["responses"]["original"] = {
                "raw_response": f"ERROR: {e}",
                "extracted_answer": "INVALID",
                "correct": False,
            }

        # --- Perturbed variants ---
        for axis in ["lexical", "syntactic", "pragmatic"]:
            perturbation = entry["perturbations"].get(axis)
            if perturbation is None:
                result["responses"][axis] = None
                continue

            try:
                raw = run_single_inference(
                    model, tokenizer, perturbation["perturbed_prompt"], model_id=model_id
                )
                extracted = extract_answer_letter(raw)
                result["responses"][axis] = {
                    "raw_response": raw,
                    "extracted_answer": extracted,
                    "correct": extracted == entry["answer_letter"],
                    "pcs_score": perturbation["pcs_score"],
                    "semantic_similarity": perturbation["semantic_similarity"],
                }
            except Exception as e:
                result["responses"][axis] = {
                    "raw_response": f"ERROR: {e}",
                    "extracted_answer": "INVALID",
                    "correct": False,
                    "pcs_score": perturbation.get("pcs_score", 0),
                    "semantic_similarity": perturbation.get("semantic_similarity", 0),
                }

        results.append(result)

        # Progress logging
        if (idx + 1) % 10 == 0 or idx == total - 1:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            eta = (total - idx - 1) / rate if rate > 0 else 0

            # Quick accuracy check
            orig_correct = sum(
                1 for r in results
                if r["responses"].get("original", {}).get("correct", False)
            )

            print(
                f"   [{idx+1}/{total}] "
                f"Orig Acc: {orig_correct}/{idx+1} ({100*orig_correct/(idx+1):.1f}%) | "
                f"Rate: {rate:.1f} q/s | ETA: {eta/60:.1f}min"
            )

    return results


# ---------------------------------------------------------------------------
# Save Results
# ---------------------------------------------------------------------------

def save_results(results: list, model_config: dict):
    """Save inference results as JSON."""
    model_id = model_config["id"]
    output_path = RESULTS_DIR / f"inference_results_{model_id}.json"

    output = {
        "metadata": {
            "model_id": model_id,
            "model_name": model_config["name"],
            "hf_id": model_config["hf_id"],
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(results),
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Results saved to: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run LLM inference on the perturbation test suite."
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Model ID to test (e.g., llama3.1-8b, mistral-7b, gemma-7b, phi3-mini, or 'all')"
    )
    parser.add_argument(
        "--test-suite", type=str, default=str(TEST_SUITE_PATH),
        help="Path to test_suite.json (default: benchmark/data/test_suite.json)"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  STEP 2: RUN LLM INFERENCE")
    print("  Testing Model Robustness Under Perturbation")
    print("=" * 70)

    # Load test suite
    suite_path = Path(args.test_suite)
    if not suite_path.exists():
        print(f"\n❌ Test suite not found: {suite_path}")
        print("   Run Step 1 first: python benchmark/build_benchmark_dataset.py")
        sys.exit(1)

    with open(suite_path, "r", encoding="utf-8") as f:
        suite_data = json.load(f)

    test_suite = suite_data["test_suite"]
    print(f"\n📂 Loaded test suite: {len(test_suite)} questions")

    # Determine which models to run
    model_ids = [args.model] if args.model != "all" else [m["id"] for m in MODELS]

    for model_id in model_ids:
        # Find model config
        model_config = next((m for m in MODELS if m["id"] == model_id), None)
        if model_config is None:
            valid_ids = [m["id"] for m in MODELS]
            print(f"\n❌ Unknown model ID: {model_id}")
            print(f"   Valid IDs: {valid_ids}")
            continue

        print(f"\n{'━' * 70}")
        print(f"  Testing: {model_config['name']}")
        print(f"  Notes: {model_config['notes']}")
        print(f"{'━' * 70}")

        overall_start = time.time()

        # Load model
        model, tokenizer = load_model(model_config)

        # Run inference
        results = run_inference_on_suite(model, tokenizer, test_suite, model_id)

        # Save
        save_results(results, model_config)

        elapsed = time.time() - overall_start
        print(f"\n⏱️  {model_config['name']}: {elapsed/60:.1f} minutes total")

        # Free GPU memory before loading next model
        import torch
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n✅ Step 2 complete. Proceed to Step 3: python benchmark/calculate_metrics.py")


if __name__ == "__main__":
    main()
