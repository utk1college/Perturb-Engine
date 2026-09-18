import json
from math import pi
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).parent / "results"
OUTPUT_DIR = RESULTS_DIR / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)


def load_reports():
    reports = {}

    report_files = [
        RESULTS_DIR / "metrics_report_inference_results_v2_phi3-mini.json",
        RESULTS_DIR / "metrics_report_inference_results_v2_llama3.1-8b.json",
        RESULTS_DIR / "metrics_report_inference_results_v2_mistral-7b.json",
        RESULTS_DIR / "metrics_report_inference_results_gemma_phase1_baseline_replicated.json",
    ]

    for report_file in report_files:

        if not report_file.exists():
            print(f"Missing report: {report_file}")
            continue

        with open(report_file, "r", encoding="utf-8") as f:
            report = json.load(f)

        model = report["metadata"]["model_name"]
        reports[model] = report["metrics"]

    return reports


def plot_robustness_radar(reports):

    categories = [
        "Accuracy",
        "Stability",
        "Consistency",
        "1 - Flip\nRate",
        "Consensus",
        "1 - Churn\nRate",
    ]

    num_vars = len(categories)

    angles = [
        n / float(num_vars) * 2 * pi
        for n in range(num_vars)
    ]

    angles += angles[:1]

    fig, ax = plt.subplots(
        figsize=(9, 8),
        subplot_kw=dict(polar=True),
    )

    for model_name, metrics in reports.items():

        accuracy = metrics[
            "accuracy"
        ][
            "original"
        ][
            "accuracy"
        ]

        stability = np.mean([
            metrics[
                "stability_score"
            ][
                "lexical"
            ][
                "stability_score"
            ],

            metrics[
                "stability_score"
            ][
                "syntactic"
            ][
                "stability_score"
            ],

            metrics[
                "stability_score"
            ][
                "pragmatic"
            ][
                "stability_score"
            ],
        ])

        consistency = np.mean([
            metrics[
                "consistency"
            ][
                "lexical"
            ][
                "consistency_rate"
            ],

            metrics[
                "consistency"
            ][
                "syntactic"
            ][
                "consistency_rate"
            ],

            metrics[
                "consistency"
            ][
                "pragmatic"
            ][
                "consistency_rate"
            ],
        ])

        flip = np.mean([
            1 - metrics[
                "flip_rate"
            ][
                "lexical"
            ][
                "flip_rate"
            ],

            1 - metrics[
                "flip_rate"
            ][
                "syntactic"
            ][
                "flip_rate"
            ],

            1 - metrics[
                "flip_rate"
            ][
                "pragmatic"
            ][
                "flip_rate"
            ],
        ])

        consensus = metrics[
            "cross_perturbation_consensus"
        ][
            "consensus_rate"
        ]

        churn = np.mean([
            1 - metrics[
                "churn_rate"
            ][
                "lexical"
            ][
                "churn_rate"
            ],

            1 - metrics[
                "churn_rate"
            ][
                "syntactic"
            ][
                "churn_rate"
            ],

            1 - metrics[
                "churn_rate"
            ][
                "pragmatic"
            ][
                "churn_rate"
            ],
        ])

        values = [
            accuracy,
            stability,
            consistency,
            flip,
            consensus,
            churn,
        ]

        values += values[:1]

        ax.plot(
            angles,
            values,
            linewidth=2.5,
            marker="o",
            markersize=5,
            label=model_name,
        )

        ax.fill(
            angles,
            values,
            alpha=0.15,
        )

    ax.set_theta_offset(pi / 2)

    ax.set_theta_direction(-1)

    ax.grid(
        color="gray",
        alpha=0.35,
        linewidth=0.8,
    )
    ax.set_axisbelow(False)
    ax.xaxis.set_zorder(100)
    ax.yaxis.set_zorder(100)

    ax.set_xticks(
        angles[:-1]
    )
    ax.tick_params(
        axis="x",
        pad=12,
    )

    ax.set_xticklabels(
        categories,
        fontsize=16,
        fontweight="bold",
    )
    for label in ax.get_xticklabels():
        label.set_zorder(100)

    ax.set_ylim(
        0,
        1,
    )

    ax.set_rlabel_position(15)

    ax.set_yticks([
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
    ])
    ax.tick_params(
        axis="y",
        pad=4,
    )

    ax.set_yticklabels(
        [
            "0.2",
            "0.4",
            "0.6",
            "0.8",
            "1.0",
        ],
        fontsize=14,
    )
    for label in ax.get_yticklabels():
        label.set_zorder(100)


    legend = ax.legend(
        loc="center left",
        bbox_to_anchor=(1.18, 0.5),
        fontsize=14,
        frameon=True,
        borderpad=0.8,
        labelspacing=0.7,
        handlelength=2.0,
        handletextpad=0.6,
    )

    legend.get_frame().set_linewidth(1.2)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "overall_robustness_radar_phase1.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        OUTPUT_DIR / "overall_robustness_radar_phase1.pdf",
        bbox_inches="tight",
    )

    plt.show()


def main():

    reports = load_reports()

    print("\nLoaded Phase 1 models:")

    for model in reports:
        print(f"- {model}")

    print(
        f"\nTotal models: {len(reports)}"
    )

    plot_robustness_radar(
        reports
    )


if __name__ == "__main__":
    main()