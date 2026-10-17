"""
Run LLM inference on the frozen Phase 2 test suite.

Usage:
    python benchmark/run_inference_phase2.py --model qwen2.5-7b
    python benchmark/run_inference_phase2.py --model llama3.1-8b
    python benchmark/run_inference_phase2.py --model mistral-7b
    python benchmark/run_inference_phase2.py --model gemma-7b

    QLoRA:
    python benchmark/run_inference_phase2.py --model qwen2.5-7b-syntactic-qlora
    python benchmark/run_inference_phase2.py --model llama3.1-8b-syntactic-qlora
    python benchmark/run_inference_phase2.py --model mistral-7b-syntactic-qlora
    python benchmark/run_inference_phase2.py --model gemma-7b-syntactic-qlora

Output:
    benchmark/results/inference_results_phase2_<model_id>.json
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from peft import PeftModel

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import (  # noqa: E402
    MAX_NEW_TOKENS,
    MODELS,
    RESULTS_DIR,
    TEMPERATURE,
)
from benchmark.run_inference import (  # noqa: E402
    load_model as load_model_v2,
    run_inference_on_suite,
)

PHASE2_TEST_PATH = _SCRIPT_DIR / "data" / "phase2_test_suite.json"


def save_results(results: list, model_config: dict) -> Path:
    model_id = model_config["id"]
    output_path = RESULTS_DIR / f"inference_results_phase2_{model_id}.json"

    output = {
        "metadata": {
            "model_id": model_id,
            "model_name": model_config["name"],
            "hf_id": model_config["hf_id"],
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(results),
            "dataset_version": "phase2",
            "test_suite_path": str(PHASE2_TEST_PATH),
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
    return output_path


def load_phase2_test_suite(path: Path) -> list:
    if not path.exists():
        print(f"\nPhase 2 test suite not found: {path}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        suite_data = json.load(f)

    test_suite = suite_data.get("test_suite")

    if not isinstance(test_suite, list):
        raise ValueError(
            "Phase 2 test suite does not contain a valid 'test_suite' list."
        )

    if len(test_suite) != 500:
        raise ValueError(
            f"Expected exactly 500 Phase 2 questions, found {len(test_suite)}."
        )

    # Verify all three perturbation axes are present and validated.
    for i, item in enumerate(test_suite):
        perturbations = item.get("perturbations", {})

        for axis in ("lexical", "syntactic", "pragmatic"):
            axis_data = perturbations.get(axis, {})

            if axis_data.get("validated") is not True:
                raise ValueError(
                    f"Phase 2 question {i} has an unvalidated {axis} perturbation."
                )

    return test_suite


def load_qlora_model(base_config: dict, adapter_id: str):
    """
    Load a base model in 4-bit and attach the corresponding QLoRA adapter.

    Supported adapters:
        qwen2.5-7b-syntactic-qlora
        llama3.1-8b-syntactic-qlora
        mistral-7b-syntactic-qlora
        gemma-7b-syntactic-qlora
    """

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    adapter_paths = {
        "qwen2.5-7b": (
            _PROJECT_ROOT
            / "benchmark"
            / "models"
            / "qwen2.5-7b-syntactic-qlora-v2"
        ),
        "qwen2.5-7b-all-perturbations-qlora-v2": (
            _PROJECT_ROOT
            / "benchmark"
            / "models"
            / "qwen2.5-7b-all-perturbations-qlora-v2"
        ),
        "llama3.1-8b": (
            _PROJECT_ROOT
            / "benchmark"
            / "models"
            / "llama3.1-8b-syntactic-qlora"
        ),
        "mistral-7b": (
            _PROJECT_ROOT
            / "benchmark"
            / "models"
            / "mistral-7b-syntactic-qlora"
        ),
        "gemma-7b": (
            _PROJECT_ROOT
            / "benchmark"
            / "models"
            / "gemma-7b-syntactic-qlora"
        ),
        "phi3-mini": (
            _PROJECT_ROOT
            / "benchmark"
            / "models"
            / "phi3-mini-syntactic-qlora"
        ),
    }

    if adapter_id not in adapter_paths:
        raise ValueError(
            f"No QLoRA adapter path configured for base model: {adapter_id}"
        )

    adapter_path = adapter_paths[adapter_id]

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"QLoRA adapter not found: {adapter_path}"
        )

    print(f"\nLoading base model in 4-bit: {base_config['hf_id']}")
    print(f"Loading QLoRA adapter: {adapter_path}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    if adapter_id == "phi3-mini":
        tokenizer = AutoTokenizer.from_pretrained(
            base_config["hf_id"],
            trust_remote_code=False,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            base_config["hf_id"],
            trust_remote_code=True,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if adapter_id == "phi3-mini":
        model = AutoModelForCausalLM.from_pretrained(
            base_config["hf_id"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=False,
            attn_implementation="eager",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_config["hf_id"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(
        model,
        str(adapter_path),
    )

    model.eval()

    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM inference on the frozen Phase 2 test suite."
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help=(
            "Model ID to test. Baseline models: "
            "llama3.1-8b, mistral-7b, gemma-7b, phi3-mini, qwen2.5-7b. "
            "QLoRA models: "
            "llama3.1-8b-syntactic-qlora, "
            "mistral-7b-syntactic-qlora, "
            "gemma-7b-syntactic-qlora, "
            "qwen2.5-7b-syntactic-qlora."
        ),
    )

    args = parser.parse_args()

    if args.model == "all":
        print("Do not run all models in one command on the shared lab machine.")
        sys.exit(1)

    # ============================================================
    # MODEL CONFIGURATION
    # ============================================================

    if args.model == "qwen2.5-7b-syntactic-qlora":

        model_config = {
            "id": "qwen2.5-7b-syntactic-qlora",
            "name": "Qwen2.5-7B-Instruct + Syntactic QLoRA",
            "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        }

    elif args.model == "qwen2.5-7b-all-perturbations-qlora-v2":

        model_config = {
            "id": "qwen2.5-7b-all-perturbations-qlora-v2",
            "name": "Qwen2.5-7B-Instruct + All-Perturbations QLoRA v2",
            "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        }

    elif args.model == "llama3.1-8b-syntactic-qlora":

        model_config = {
            "id": "llama3.1-8b-syntactic-qlora",
            "name": "Meta Llama-3.1-8B Instruct + Syntactic QLoRA",
            "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        }

    elif args.model == "mistral-7b-syntactic-qlora":

        model_config = {
            "id": "mistral-7b-syntactic-qlora",
            "name": "Mistral-7B-Instruct-v0.3 + Syntactic QLoRA",
            "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
        }

    elif args.model == "gemma-7b-syntactic-qlora":

        model_config = {
            "id": "gemma-7b-syntactic-qlora",
            "name": "Google Gemma-7B-It + Syntactic QLoRA",
            "hf_id": "google/gemma-7b-it",
        }

    elif args.model == "phi3-mini-syntactic-qlora":

        model_config = {
            "id": "phi3-mini-syntactic-qlora",
            "name": "Microsoft Phi-3 Mini + Syntactic QLoRA",
            "hf_id": "microsoft/Phi-3-mini-4k-instruct",
        }

    else:

        model_config = next(
            (model for model in MODELS if model["id"] == args.model),
            None,
        )

    if model_config is None:

        valid_ids = [model["id"] for model in MODELS]

        valid_ids.extend([
            "qwen2.5-7b-syntactic-qlora",
            "qwen2.5-7b-all-perturbations-qlora-v1",
            "llama3.1-8b-syntactic-qlora",
            "mistral-7b-syntactic-qlora",
            "gemma-7b-syntactic-qlora",
            "phi3-mini-syntactic-qlora",
        ])

        print(f"Unknown model ID: {args.model}")
        print(f"Valid IDs: {valid_ids}")

        sys.exit(1)

    # ============================================================
    # LOAD FROZEN PHASE 2 TEST SET
    # ============================================================

    print("=" * 70)
    print("PHASE 2: RUN LLM INFERENCE")
    print("Dataset: benchmark/data/phase2_test_suite.json")
    print("=" * 70)

    test_suite = load_phase2_test_suite(PHASE2_TEST_PATH)

    print(f"\nLoaded Phase 2 test suite: {len(test_suite)} questions")
    print(f"Testing: {model_config['name']}")

    overall_start = time.time()

    # ============================================================
    # LOAD MODEL
    # ============================================================

    if args.model == "qwen2.5-7b-syntactic-qlora":

        base_config = next(
            model for model in MODELS
            if model["id"] == "qwen2.5-7b"
        )

        model, tokenizer = load_qlora_model(
            base_config,
            "qwen2.5-7b"
        )

    elif args.model == "qwen2.5-7b-all-perturbations-qlora-v2":

        base_config = next(
            model for model in MODELS
            if model["id"] == "qwen2.5-7b"
        )

        model, tokenizer = load_qlora_model(
            base_config,
            "qwen2.5-7b-all-perturbations-qlora-v2"
        )

    elif args.model == "llama3.1-8b-syntactic-qlora":

        base_config = next(
            model for model in MODELS
            if model["id"] == "llama3.1-8b"
        )

        model, tokenizer = load_qlora_model(
            base_config,
            "llama3.1-8b",
        )

    elif args.model == "mistral-7b-syntactic-qlora":

        base_config = next(
            model for model in MODELS
            if model["id"] == "mistral-7b"
        )

        model, tokenizer = load_qlora_model(
            base_config,
            "mistral-7b",
        )

    elif args.model == "gemma-7b-syntactic-qlora":

        base_config = next(
            model for model in MODELS
            if model["id"] == "gemma-7b"
        )

        model, tokenizer = load_qlora_model(
            base_config,
            "gemma-7b"
        )
    elif args.model == "phi3-mini-syntactic-qlora":

        base_config = next(
            model for model in MODELS
            if model["id"] == "phi3-mini"
        )

        model, tokenizer = load_qlora_model(
            base_config,
            "phi3-mini",
        )

    else:

        # Baseline model — unchanged common inference path.
        model, tokenizer = load_model_v2(model_config)

    # ============================================================
    # RUN INFERENCE
    # ============================================================

    results = run_inference_on_suite(
        model,
        tokenizer,
        test_suite,
        args.model,
    )

    # ============================================================
    # SAVE RESULTS
    # ============================================================

    save_results(results, model_config)

    elapsed = time.time() - overall_start

    print(
        f"\n{model_config['name']}: "
        f"{elapsed / 60:.1f} minutes total"
    )

    # ============================================================
    # FREE GPU MEMORY
    # ============================================================

    import torch

    del model, tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\nPhase 2 inference complete.")


if __name__ == "__main__":
    main()