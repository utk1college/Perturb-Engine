import os
import json
import re
import time
from pathlib import Path

from openai import OpenAI

# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = SCRIPT_DIR / "results" / "inference_results_nemotron-3.5.json"
TEST_SUITE_PATH = SCRIPT_DIR / "data" / "test_suite_v2.json"

# ============================================================
# NEMOTRON SETTINGS
# Same API/model setup as existing inference script
# ============================================================

MODEL_ID = "nvidia/nemotron-3.5-lightning-30b-a3b"
API_BASE_URL = "https://integrate.api.nvidia.com/v1"

MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0
REASONING_BUDGET = 0

REQUEST_INTERVAL_SECONDS = 10
MAX_ATTEMPTS = 5

client = OpenAI(
    api_key=os.environ["NVIDIA_API_KEY"],
    base_url=API_BASE_URL,
    timeout=90.0,
    max_retries=0,
)

# ============================================================
# ONLY THESE RESPONSES ARE REPAIRED
# ============================================================

TARGETS = {
    (5, "syntactic"),
    (9, "lexical"),
    (14, "original"),
    (16, "pragmatic"),
    (20, "original"),
    (22, "original"),
    (23, "pragmatic"),
    (41, "syntactic"),
    (41, "pragmatic"),
    (48, "lexical"),
    (49, "lexical"),
    (51, "lexical"),
    (51, "pragmatic"),
    (53, "original"),
    (53, "lexical"),
    (53, "syntactic"),
    (55, "pragmatic"),
    (63, "syntactic"),
    (89, "syntactic"),
    (115, "pragmatic"),
    (159, "original"),
    (168, "original"),
    (168, "syntactic"),
    (207, "lexical"),
    (214, "original"),
    (214, "syntactic"),
    (239, "pragmatic"),
    (240, "lexical"),
    (241, "syntactic"),
    (243, "lexical"),
    (253, "pragmatic"),
    (254, "syntactic"),
    (398, "syntactic"),
    (405, "original"),
    (413, "pragmatic"),
    (497, "lexical"),
}

# ============================================================
# ANSWER EXTRACTION
# ============================================================

def extract_nemotron_answer(text):
    if not text:
        return None

    text = text.strip()

    patterns = [
        r"\b(?:final answer|answer|correct answer)\s*(?:is|:)\s*\**\s*([ABCD])\b",
        r"\b(?:choice|option)\s*(?:is|:)?\s*\**\s*([ABCD])\b",
        r"^\s*\**\s*([ABCD])\s*\)",
        r"^\s*\**\s*([ABCD])\s*\**\s*$",
    ]

    for pattern in patterns:
        matches = re.findall(
            pattern,
            text,
            re.IGNORECASE | re.MULTILINE,
        )
        if matches:
            return matches[-1].upper()

    return None


# ============================================================
# API CALL
# ============================================================

def call_nemotron(prompt):
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        extra_body={
            "reasoning_budget": REASONING_BUDGET,
            "chat_template_kwargs": {
                "enable_thinking": False
            },
        },
    )

    return response.choices[0].message.content or ""


# ============================================================
# LOAD
# ============================================================

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    results_data = json.load(f)

with open(TEST_SUITE_PATH, "r", encoding="utf-8") as f:
    suite_data = json.load(f)

test_suite = suite_data["test_suite"]

suite_by_id = {
    entry["id"]: entry
    for entry in test_suite
}

results_by_id = {
    entry["id"]: entry
    for entry in results_data["results"]
}

print("=" * 70)
print("NEMOTRON TARGETED REPAIR")
print("=" * 70)
print(f"Targets: {len(TARGETS)}")
print()

# ============================================================
# VERIFY TARGETS EXIST
# ============================================================

missing = []

for qid, axis in sorted(TARGETS):
    if qid not in suite_by_id:
        missing.append((qid, axis, "missing from test suite"))
    elif qid not in results_by_id:
        missing.append((qid, axis, "missing from results"))
    elif axis != "original" and suite_by_id[qid]["perturbations"].get(axis) is None:
        missing.append((qid, axis, "missing perturbation"))

if missing:
    print("ERROR: Target validation failed:")
    for item in missing:
        print(item)
    raise SystemExit(1)

# ============================================================
# BACKUP
# ============================================================

backup_path = RESULTS_PATH.with_suffix(".backup.json")

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    original_bytes = f.read()

with open(backup_path, "w", encoding="utf-8") as f:
    f.write(original_bytes)

print(f"Backup created: {backup_path}")
print()

# ============================================================
# REPAIR
# ============================================================

targets_sorted = sorted(TARGETS)

successes = 0
failures = []

for n, (qid, axis) in enumerate(targets_sorted, 1):

    result_entry = results_by_id[qid]
    suite_entry = suite_by_id[qid]

    if axis == "original":
        prompt = suite_entry["original_prompt"]
    else:
        prompt = suite_entry["perturbations"][axis]["perturbed_prompt"]

    print(f"[{n}/{len(TARGETS)}] ID {qid} | {axis}")

    raw = None
    extracted = None

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:
            raw = call_nemotron(prompt)
            extracted = extract_nemotron_answer(raw)

            if extracted is not None:
                break

            print(
                f"  Attempt {attempt}: "
                f"no valid A/B/C/D extracted"
            )

        except Exception as e:
            print(
                f"  Attempt {attempt}: "
                f"{type(e).__name__}: {e}"
            )

        if attempt < MAX_ATTEMPTS:
            time.sleep(15)

    # --------------------------------------------------------
    # Successful repair
    # --------------------------------------------------------

    if raw is not None and extracted is not None:

        response = result_entry["responses"][axis]

        # Preserve PCS + semantic similarity for perturbations.
        old_pcs = response.get("pcs_score") if axis != "original" else None
        old_semantic = (
            response.get("semantic_similarity")
            if axis != "original"
            else None
        )

        response["raw_response"] = raw
        response["extracted_answer"] = extracted
        response["correct"] = (
            extracted == result_entry["answer_letter"]
        )

        if axis != "original":
            response["pcs_score"] = old_pcs
            response["semantic_similarity"] = old_semantic

        successes += 1

        print(
            f"  FIXED: {extracted} "
            f"(expected {result_entry['answer_letter']})"
        )

    # --------------------------------------------------------
    # Failed repair
    # --------------------------------------------------------

    else:
        failures.append((qid, axis))
        print("  FAILED — existing response left unchanged")

    # Don't hammer API
    if n < len(targets_sorted):
        time.sleep(REQUEST_INTERVAL_SECONDS)

# ============================================================
# SAVE
# ============================================================

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(
        results_data,
        f,
        indent=2,
        ensure_ascii=False,
    )

# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("REPAIR COMPLETE")
print("=" * 70)
print(f"Targets:  {len(TARGETS)}")
print(f"Fixed:    {successes}")
print(f"Failed:   {len(failures)}")

if failures:
    print()
    print("Failed targets:")
    for qid, axis in failures:
        print(f"  ID {qid} | {axis}")

print()
print(f"Updated: {RESULTS_PATH}")
print(f"Backup:  {backup_path}")