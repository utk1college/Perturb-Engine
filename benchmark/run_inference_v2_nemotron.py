import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import MAX_NEW_TOKENS, RESULTS_DIR, TEMPERATURE
import re


MODEL_ID = "nemotron-3.5"
MODEL_NAME = "NVIDIA Nemotron 3.5 Lightning 30B-A3B"
API_MODEL_ID = "nvidia/nemotron-3.5-lightning-30b-a3b"
API_BASE_URL = "https://integrate.api.nvidia.com/v1"

TEST_SUITE_PATH = _SCRIPT_DIR / "data" / "test_suite_v2.json"

# Compatible with benchmark/calculate_metrics_v3.py
OUTPUT_PATH = RESULTS_DIR / f"inference_results_{MODEL_ID}.json"
TEST_OUTPUT_PATH = RESULTS_DIR / f"inference_results_{MODEL_ID}_test_one.json"

SEED = 42
REASONING_BUDGET = 0
MAX_ATTEMPTS = 5
REQUEST_INTERVAL_SECONDS = 10


def load_test_suite() -> list:
    with open(TEST_SUITE_PATH, "r", encoding="utf-8") as file:
        suite_data = json.load(file)

    test_suite = suite_data["test_suite"]

    if suite_data.get("statistics", {}).get("all_three_axes") != len(test_suite):
        raise ValueError("test_suite_v2.json does not have full tri-axis coverage.")

    return test_suite


def create_client() -> OpenAI:
    api_key = os.environ.get("NVIDIA_API_KEY")

    if not api_key:
        raise EnvironmentError(
            'NVIDIA_API_KEY is not set. Run: $env:NVIDIA_API_KEY="YOUR_API_KEY"'
        )

    return OpenAI(
        base_url=API_BASE_URL,
        api_key=api_key,
        timeout=90.0,
        max_retries=0,
    )


def call_nemotron(client: OpenAI, prompt: str) -> str:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(
                model=API_MODEL_ID,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_tokens=MAX_NEW_TOKENS,
                seed=SEED,
                stream=False,
                extra_body={
                    "reasoning_budget": REASONING_BUDGET,
                    "chat_template_kwargs": {
                    "enable_thinking": False
                    },
                },
            )

            content = response.choices[0].message.content

            if not content:
                raise RuntimeError("Empty API response.")

            time.sleep(REQUEST_INTERVAL_SECONDS)
            return content.strip()

        except (APIConnectionError, APIStatusError, RateLimitError) as error:
            if attempt == MAX_ATTEMPTS:
                raise

            wait_seconds = min(120, 15 * attempt)
            print(
                f"API request failed ({type(error).__name__}). "
                f"Retrying in {wait_seconds}s..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError("API request failed.")

def extract_nemotron_answer(text):
    text = text.strip()

    patterns = [
        r'\b(?:final answer|answer|correct answer)\s*(?:is|:)\s*\**\s*([ABCD])\b',
        r'\b(?:choice|option)\s*(?:is|:)?\s*\**\s*([ABCD])\b',
        r'^\s*\**\s*([ABCD])\s*\)',
        r'^\s*\**\s*([ABCD])\s*\**\s*$',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()

    return None

def make_response(
    raw_response: str,
    answer_letter: str,
    perturbation: dict | None = None,
) -> dict:
    extracted_answer = extract_nemotron_answer(raw_response)

    response = {
        "raw_response": raw_response,
        "extracted_answer": extracted_answer,
        "correct": extracted_answer == answer_letter,
    }

    if perturbation is not None:
        response["pcs_score"] = perturbation["pcs_score"]
        response["semantic_similarity"] = perturbation["semantic_similarity"]

    return response


def make_error(error: Exception, perturbation: dict | None = None) -> dict:
    response = {
        "raw_response": f"ERROR: {type(error).__name__}: {error}",
        "extracted_answer": "INVALID",
        "correct": False,
    }

    if perturbation is not None:
        response["pcs_score"] = perturbation.get("pcs_score", 0)
        response["semantic_similarity"] = perturbation.get("semantic_similarity", 0)

    return response


def evaluate_question(client: OpenAI, entry: dict) -> dict:
    result = {
        "id": entry["id"],
        "subject": entry["subject"],
        "answer_letter": entry["answer_letter"],
        "responses": {},
    }

    try:
        raw_response = call_nemotron(client, entry["original_prompt"])
        result["responses"]["original"] = make_response(
            raw_response,
            entry["answer_letter"],
        )
    except Exception as error:
        result["responses"]["original"] = make_error(error)

    for axis in ("lexical", "syntactic", "pragmatic"):
        perturbation = entry["perturbations"].get(axis)

        if perturbation is None:
            result["responses"][axis] = None
            continue

        try:
            raw_response = call_nemotron(
                client,
                perturbation["perturbed_prompt"],
            )
            result["responses"][axis] = make_response(
                raw_response,
                entry["answer_letter"],
                perturbation,
            )
        except Exception as error:
            result["responses"][axis] = make_error(error, perturbation)

    return result


def save_results(results: list, output_path: Path, is_test_run: bool) -> None:
    output = {
        "metadata": {
            "model_id": MODEL_ID,
            "model_name": MODEL_NAME,
            "hf_id": API_MODEL_ID,
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(results),
            "dataset_version": "v2",
            "test_suite_path": str(TEST_SUITE_PATH.resolve()),
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "reasoning_budget": REASONING_BUDGET,
            "request_interval_seconds": REQUEST_INTERVAL_SECONDS,
            "inference_provider": "NVIDIA hosted API",
            "api_base_url": API_BASE_URL,
            "is_test_run": is_test_run,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)


def load_completed_results(output_path: Path) -> dict[int, dict]:
    with open(output_path, "r", encoding="utf-8") as file:
        output = json.load(file)

    if output.get("metadata", {}).get("model_id") != MODEL_ID:
        raise ValueError(f"{output_path} is not a {MODEL_ID} result file.")

    return {result["id"]: result for result in output.get("results", [])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-one", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.test_one and args.resume:
        parser.error("--test-one and --resume cannot be used together.")

    test_suite = load_test_suite()

    if args.test_one:
        test_suite = test_suite[:1]
        output_path = TEST_OUTPUT_PATH
        completed = {}
    else:
        output_path = OUTPUT_PATH
        completed = (
            load_completed_results(output_path)
            if args.resume and output_path.exists()
            else {}
        )

    client = create_client()
    results = []
    start_time = time.time()

    for index, entry in enumerate(test_suite, start=1):
        if entry["id"] in completed:
            results.append(completed[entry["id"]])
            print(f"[{index}/{len(test_suite)}] Already completed")
            continue

        print(f"[{index}/{len(test_suite)}] {entry['subject']}")

        result = evaluate_question(client, entry)
        results.append(result)

        save_results(results, output_path, args.test_one)

        original_correct = sum(
            item["responses"]["original"]["correct"]
            for item in results
        )

        elapsed_minutes = (time.time() - start_time) / 60

        print(
            f"Original accuracy: {original_correct}/{len(results)} "
            f"({100 * original_correct / len(results):.2f}%) | "
            f"Elapsed: {elapsed_minutes:.1f} min"
        )

    save_results(results, output_path, args.test_one)
    print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    main()