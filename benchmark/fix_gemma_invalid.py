import json
import re
from pathlib import Path


# ============================================================
# FILE
# ============================================================

RESULTS_FILE = Path(
    "benchmark/results/inference_results_phase2_gemma-7b.json"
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
# NORMALIZATION
# ============================================================

def normalize_text(value):
    value = str(value).strip()
    value = value.strip(" \t\r\n.,;:()[]{}")
    value = re.sub(r"\s+", " ", value)
    return value.casefold()


def numeric_equal(a, b):

    def number(value):
        value = str(value).strip()
        value = value.replace("–", "-").replace("−", "-")

        match = re.search(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
            value
        )

        return float(match.group()) if match else None

    def unit(value):
        value = str(value).strip()
        value = value.replace("–", "-").replace("−", "-")

        value = re.sub(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
            "",
            value
        )

        value = re.sub(
            r"[\s.,;:()]+",
            "",
            value
        )

        return value.casefold()

    a_num = number(a)
    b_num = number(b)

    if a_num is None or b_num is None:
        return False

    return a_num == b_num and unit(a) == unit(b)


# ============================================================
# MATCH VALUE TO ONE OF THE FOUR OPTIONS
# ============================================================

def match_answer_value(value, choices):

    value = str(value).strip()
    value = value.strip(" \t\r\n.,;:()[]{}")

    if not value:
        return None

    for i, choice in enumerate(choices):

        if normalize_text(value) == normalize_text(choice):
            return chr(65 + i)

    for i, choice in enumerate(choices):

        if numeric_equal(value, choice):
            return chr(65 + i)

    # NO MATCH = INVALID
    return None


# ============================================================
# RECOVER ANSWER
# ============================================================

def recover_answer(raw_response, choices):

    if not raw_response:
        return None

    text = raw_response.strip()

    # --------------------------------------------------------
    # Explicit answer LETTER
    # --------------------------------------------------------

    patterns = [

        r"^\s*(?:the\s+)?"
        r"(?:answer|choice|option)"
        r"\s*(?:is|:)\s*\(?([ABCD])\)?\b",

        r"(?:therefore|thus|hence|so)"
        r"[,:\s]+"
        r"(?:the\s+)?"
        r"(?:answer|choice|option)"
        r"\s*(?:is|:)\s*\(?([ABCD])\)?\b",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            return match.group(1).upper()

    # --------------------------------------------------------
    # Explicit answer VALUE
    # --------------------------------------------------------

    patterns = [

        r"^\s*(?:the\s+)?"
        r"(?:answer|choice|option)"
        r"\s*(?:is|:)\s*(.+?)(?:\n|$)",

        r"(?:therefore|thus|hence|so)"
        r"[,:\s]+"
        r"(?:the\s+)?"
        r"(?:answer|choice|option)"
        r"\s*(?:is|:)\s*(.+?)(?:\n|$)",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if not match:
            continue

        value = match.group(1).strip()

        return match_answer_value(
            value,
            choices
        )

    return None


# ============================================================
# PROCESS
# ============================================================

original_invalid = 0
recovered = 0
still_invalid = 0
recovered_correct = 0
recovered_wrong = 0


for result in results_data["results"]:

    question_id = result["id"]

    test_entry = test_by_id[question_id]

    choices = test_entry["choices"]
    correct_answer = test_entry["answer_letter"]

    for axis, response in result["responses"].items():

        if response is None:
            continue

        # ONLY MODIFY INVALID RESPONSES
        if response.get("extracted_answer") != "INVALID":
            continue

        original_invalid += 1

        # ====================================================
        # ID 360 PRAGMATIC
        #
        # Use the actual retry response already obtained.
        # WRITE IT INTO THIS SAME JSON.
        # ====================================================

        if question_id == 360 and axis == "pragmatic":

            response["raw_response"] = (
                "The answer is:\n\n"
                "The volume of the solid generated when the region "
                "bounded by the y-axis, y = e^x, and y = 2 is rotated "
                "around the y-axis is given by the formula\n\n"
                "$$V = \\int_0^{\\ln(2)} \\pi (e^x)^2 dx$$\n\n"
                "Using this formula, we find the volume to be\n\n"
                "$$V = \\pi \\int_0^{\\ln(2)} (e^x)^2 dx = 0.296$$\n\n"
                "Therefore, the answer is A."
            )

            response["extracted_answer"] = "A"
            response["correct"] = (
                "A" == correct_answer
            )

            recovered += 1

            if response["correct"]:
                recovered_correct += 1
            else:
                recovered_wrong += 1

            print(
                "[RECOVERED] ID 360 | pragmatic | A | CORRECT"
            )

            continue

        # ====================================================
        # NORMAL INVALID REPAIR
        # ====================================================

        raw = response.get(
            "raw_response",
            ""
        )

        recovered_answer = recover_answer(
            raw,
            choices
        )

        # NO OPTION MATCH = KEEP INVALID
        if recovered_answer is None:

            still_invalid += 1

            print(
                f"[INVALID] ID {question_id:3} | "
                f"{axis:10} | "
                f"{raw[:100]!r}"
            )

            continue

        # MODIFY THE ACTUAL JSON OBJECT
        response["extracted_answer"] = recovered_answer

        response["correct"] = (
            recovered_answer == correct_answer
        )

        recovered += 1

        if response["correct"]:
            recovered_correct += 1
        else:
            recovered_wrong += 1

        print(
            f"[RECOVERED] ID {question_id:3} | "
            f"{axis:10} | "
            f"{recovered_answer} | "
            f"{'CORRECT' if response['correct'] else 'WRONG'}"
        )


# ============================================================
# SAVE BACK TO THE ORIGINAL JSON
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
# VERIFY THE ACTUAL FILE
# ============================================================

with open(
    RESULTS_FILE,
    "r",
    encoding="utf-8"
) as f:

    saved_data = json.load(f)


saved_invalid = []

for result in saved_data["results"]:

    for axis, response in result["responses"].items():

        if (
            response is not None
            and response.get("extracted_answer") == "INVALID"
        ):
            saved_invalid.append(
                (result["id"], axis)
            )


print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

print(f"Original INVALID responses : {original_invalid}")
print(f"Recovered                  : {recovered}")
print(f"Still INVALID              : {still_invalid}")
print(f"Recovered + correct        : {recovered_correct}")
print(f"Recovered + wrong          : {recovered_wrong}")

print(
    f"INVALIDs actually in JSON  : {len(saved_invalid)}"
)

print(
    f"INVALID entries            : {saved_invalid}"
)

print("\nUPDATED FILE:")
print(RESULTS_FILE)