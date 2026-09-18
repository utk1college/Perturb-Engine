import json
import torch
from pathlib import Path

from run_inference import load_model, run_single_inference, extract_answer_letter
from benchmark.config import MODELS


# ============================================================
# FILES
# ============================================================

RESULTS_FILE = Path(
    "benchmark/results/inference_results_phase2_llama3.1-8b.json"
)

TEST_SUITE_FILE = Path(
    "benchmark/data/phase2_test_suite.json"
)


# ============================================================
# LOAD
# ============================================================

with open(RESULTS_FILE, "r", encoding="utf-8") as f:
    results_data = json.load(f)

with open(TEST_SUITE_FILE, "r", encoding="utf-8") as f:
    test_data = json.load(f)

test_by_id = {
    entry["id"]: entry
    for entry in test_data["test_suite"]
}


# ============================================================
# FIND CURRENT INVALIDS
# ============================================================

targets = []

for result in results_data["results"]:

    for axis, response in result["responses"].items():

        if response is None:
            continue

        if response.get("extracted_answer") == "INVALID":
            targets.append(
                (result["id"], axis)
            )


print("=" * 70)
print("LLAMA INVALID RETRY")
print("=" * 70)
print(f"INVALID responses found: {len(targets)}")
print("Retry MAX_NEW_TOKENS: 512")
print()


# ============================================================
# LOAD LLAMA
# ============================================================

model_config = None

for config in MODELS:

    if config["id"] == "llama3.1-8b":
        model_config = config
        break

if model_config is None:
    raise RuntimeError(
        "llama3.1-8b not found in benchmark/config.py"
    )

model, tokenizer = load_model(model_config)


# ============================================================
# RETRY
# ============================================================

recovered = 0
recovered_correct = 0
recovered_wrong = 0
still_invalid = 0


for index, (question_id, axis) in enumerate(
    targets,
    start=1
):

    result = next(
        x for x in results_data["results"]
        if x["id"] == question_id
    )

    test_entry = test_by_id[question_id]

    response = result["responses"][axis]

    # --------------------------------------------------------
    # USE THE EXACT SAME PROMPT STORED IN THE TEST SUITE
    # --------------------------------------------------------

    if axis == "original":

        prompt = test_entry["original_prompt"]

    else:

        prompt = test_entry["perturbations"][axis]["perturbed_prompt"]


    print(
        f"[{index}/{len(targets)}] "
        f"ID {question_id} | {axis}"
    )


    # --------------------------------------------------------
    # RETRY WITH 128 TOKENS
    # --------------------------------------------------------

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=4096,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    raw_response = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    extracted = extract_answer_letter(raw_response)

    # --------------------------------------------------------
    # UPDATE ONLY THIS INVALID ENTRY
    # --------------------------------------------------------

    response["raw_response"] = raw_response

    response["extracted_answer"] = extracted


    if extracted == "INVALID":

        response["correct"] = False

        still_invalid += 1

        print("  -> STILL INVALID")

    else:

        response["correct"] = (
            extracted == test_entry["answer_letter"]
        )

        recovered += 1

        if response["correct"]:

            recovered_correct += 1

            print(
                f"  -> {extracted} | CORRECT"
            )

        else:

            recovered_wrong += 1

            print(
                f"  -> {extracted} | WRONG"
            )


# ============================================================
# SAVE IN PLACE
# ============================================================

with open(
    RESULTS_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results_data,
        f,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# VERIFY
# ============================================================

with open(
    RESULTS_FILE,
    "r",
    encoding="utf-8"
) as f:

    saved_data = json.load(f)


remaining_invalid = []

for result in saved_data["results"]:

    for axis, response in result["responses"].items():

        if (
            response is not None
            and response.get("extracted_answer") == "INVALID"
        ):

            remaining_invalid.append(
                (result["id"], axis)
            )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("LLAMA INVALID RETRY COMPLETE")
print("=" * 70)

print(
    f"Originally INVALID : {len(targets)}"
)

print(
    f"Recovered          : {recovered}"
)

print(
    f"  Correct          : {recovered_correct}"
)

print(
    f"  Wrong            : {recovered_wrong}"
)

print(
    f"Still INVALID      : {still_invalid}"
)

print(
    f"INVALID in JSON    : {len(remaining_invalid)}"
)

print()
print("Remaining INVALID:")
print(remaining_invalid)

print()
print("Updated:")
print(RESULTS_FILE)












