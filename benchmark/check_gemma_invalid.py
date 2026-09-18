import json

with open(
    "benchmark/results/inference_results_phase2_gemma-7b-fixed.json",
    encoding="utf-8"
) as f:
    results = json.load(f)["results"]

with open(
    "benchmark/data/phase2_test_suite.json",
    encoding="utf-8"
) as f:
    suite = json.load(f)["test_suite"]

questions = {x["id"]: x for x in suite}

for r in results:
    for axis, response in r["responses"].items():

        if response and response.get("extracted_answer") == "INVALID":
            q = questions[r["id"]]

            print("=" * 80)
            print(f"ID:       {r['id']}")
            print(f"Axis:     {axis}")
            print(f"Question: {q['question']}")
            print(f"Choices:  {q['choices']}")
            print(f"Correct:  {r['answer_letter']}")
            print(f"RAW:      {response['raw_response']}")
            print()