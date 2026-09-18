from pathlib import Path
import json
import math

from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


MODELS = {
    "Phi-3 Mini": RESULTS_DIR / "inference_results_v2_phi3-mini.json",
    "Llama-3.1-8B": RESULTS_DIR / "inference_results_v2_llama3.1-8b.json",
    "Mistral-7B": RESULTS_DIR / "inference_results_v2_mistral-7b.json",
    "Gemma-7B": RESULTS_DIR / "inference_results_gemma_phase1_baseline_replicated.json",
}


PERTURBATIONS = [
    "lexical",
    "syntactic",
    "pragmatic",
]


def load_results(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "results" not in data:
        raise ValueError(
            f"'results' field not found in {filepath}"
        )

    return data["results"]


def analyse(results, model_name, perturbation):
    a = 0
    b = 0
    c = 0
    d = 0

    for question in results:
        original = question["responses"]["original"]["correct"]
        perturbed = question["responses"][perturbation]["correct"]

        if original and perturbed:
            a += 1
        elif original and not perturbed:
            b += 1
        elif not original and perturbed:
            c += 1
        else:
            d += 1

    table = [
        [a, b],
        [c, d],
    ]

    test = mcnemar(
        table,
        exact=False,
        correction=True,
    )

    b_adj = b if b > 0 else 0.5
    c_adj = c if c > 0 else 0.5

    matched_or = b_adj / c_adj

    se = math.sqrt(
        (1 / b_adj) + (1 / c_adj)
    )

    log_or = math.log(matched_or)

    ci_low = math.exp(
        log_or - 1.96 * se
    )

    ci_high = math.exp(
        log_or + 1.96 * se
    )

    return {
        "model": model_name,
        "perturbation": perturbation,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "matched_or": matched_or,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "chi_square": test.statistic,
        "p_value": test.pvalue,
    }


def main():
    phase1_results = []

    print("=" * 120)
    print("PHASE 1 STATISTICAL VALIDATION")
    print("McNemar's Test + Matched Odds Ratio + Holm Correction")
    print("=" * 120)

    for model_name, filepath in MODELS.items():

        if not filepath.exists():
            raise FileNotFoundError(
                f"Result file not found for {model_name}: {filepath}"
            )

        results = load_results(filepath)

        print(
            f"\nLoaded {model_name}: "
            f"{len(results)} questions"
        )

        for perturbation in PERTURBATIONS:
            result = analyse(
                results,
                model_name,
                perturbation,
            )

            phase1_results.append(result)

    raw_pvalues = [
        result["p_value"]
        for result in phase1_results
    ]

    reject, corrected_pvalues, _, _ = multipletests(
        raw_pvalues,
        alpha=0.05,
        method="holm",
    )

    print()
    print("=" * 120)
    print(
        f"{'Model':<18}"
        f"{'Perturbation':<15}"
        f"{'Matched OR (95% CI)':<28}"
        f"{'McNemar χ²':>14}"
        f"{'Raw p':>14}"
        f"{'Holm p':>14}"
        f"{'Significant':>15}"
    )
    print("-" * 120)

    for result, corrected_p, significant in zip(
        phase1_results,
        corrected_pvalues,
        reject,
    ):
        print(
            f"{result['model']:<18}"
            f"{result['perturbation'].capitalize():<15}"
            f"{result['matched_or']:.2f} "
            f"({result['ci_low']:.2f}-{result['ci_high']:.2f})"
            f"{result['chi_square']:>14.3f}"
            f"{result['p_value']:>14.6g}"
            f"{corrected_p:>14.6g}"
            f"{'Yes' if significant else 'No':>15}"
        )

    print("=" * 120)

    print()
    print("CONTINGENCY TABLES")
    print("-" * 60)

    for result in phase1_results:
        print(
            f"{result['model']} - "
            f"{result['perturbation'].capitalize()}: "
            f"[[{result['a']}, {result['b']}], "
            f"[{result['c']}, {result['d']}]]"
        )

    print()
    print("=" * 120)
    print("STATISTICAL VALIDATION SUMMARY")
    print("=" * 120)
    print(f"Models: {len(MODELS)}")
    print("Models included: Phi-3 Mini, Llama-3.1-8B, Mistral-7B, Gemma-7B")
    print("Perturbations: Lexical, Syntactic, Pragmatic")
    print(f"Total tests: {len(phase1_results)}")
    print("Test: Continuity-corrected McNemar's test")
    print("Effect size: Matched-pairs odds ratio")
    print("Confidence interval: 95%")
    print("Multiple-testing correction: Holm")
    print("Significance level: α = 0.05")
    print("Matched OR direction: b / c")

    significant_count = sum(reject)

    print(
        f"Significant after Holm correction: "
        f"{significant_count}/{len(phase1_results)}"
    )

    print("=" * 120)


if __name__ == "__main__":
    main()