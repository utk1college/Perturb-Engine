"""
Benchmark Configuration
========================
Central configuration for the LLM robustness benchmarking pipeline.
All paths, model IDs, thresholds, and dataset parameters live here.

Modify this file to change:
  - Which LLMs to test
  - How many MMLU samples to use
  - Where outputs are saved
  - Hardware requirements and batch sizes
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
DATA_DIR = BENCHMARK_DIR / "data"
RESULTS_DIR = BENCHMARK_DIR / "results"

# Ensure output directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset Configuration
# ---------------------------------------------------------------------------

# Using MMLU (Massive Multitask Language Understanding) from HuggingFace
DATASET_NAME = "cais/mmlu"
DATASET_SPLIT = "test"  # MMLU test split

# MMLU subjects to sample from (diverse coverage)
MMLU_SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_physics",
    "conceptual_physics",
    "computer_security",
    "electrical_engineering",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_physics",
    "high_school_computer_science",
    "high_school_mathematics",
    "logical_fallacies",
    "machine_learning",
    "world_religions",
]

# How many questions total in the final test suite
NUM_SAMPLES = 500
# Sampling strategy: stratified — equal samples per subject for maximum diversity
# With 18 subjects and 500 target → ~28 questions per subject
SAMPLING_SEED = 42
# Number of perturbations per axis to attempt per question
PERTURBATIONS_PER_AXIS = 1  # We only need the best validated one per axis

# ---------------------------------------------------------------------------
# Test Suite Output
# ---------------------------------------------------------------------------

TEST_SUITE_PATH = DATA_DIR / "test_suite.json"
INFERENCE_RESULTS_PATH = RESULTS_DIR / "inference_results.json"
METRICS_REPORT_PATH = RESULTS_DIR / "metrics_report.json"
METRICS_CSV_PATH = RESULTS_DIR / "metrics_detailed.csv"
SUMMARY_CSV_PATH = RESULTS_DIR / "metrics_summary.csv"

# ---------------------------------------------------------------------------
# LLM Model Registry
# ---------------------------------------------------------------------------
# Each entry: {id, name, hf_id, type, vram_gb, notes}
#   type: "local" = load with transformers, "api" = call external endpoint
#   vram_gb: approximate GPU VRAM needed for inference

MODELS = [
    {
      "id": "llama3.1-8b",
      "name": "Meta Llama-3.1-8B Instruct",
      "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "type": "local",
        "vram_gb": 16,
        "notes": "Baseline standard. Test this FIRST.",
    },
    {
        "id": "mistral-7b",
        "name": "Mistral-7B Instruct v0.3",
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "type": "local",
        "vram_gb": 14,
        "notes": "European competitor. Different training philosophy.",
    },
    {
        "id": "gemma-7b",
        "name": "Google Gemma-7B-It",
        "hf_id": "google/gemma-7b-it",
        "type": "local",
        "vram_gb": 16,
        "notes": "Google's open-weight model. RLHF + safety tuning.",
    },
    {
        "id": "phi3-mini",
        "name": "Microsoft Phi-3 Mini (3.8B) Instruct",
        "hf_id": "microsoft/Phi-3-mini-4k-instruct",
        "type": "local",
        "vram_gb": 8,
        "notes": "Trained on synthetic 'textbook quality' data. Smallest model — test fragility.",
    },
    {
        "id": "qwen2.5-7b",
        "name": "Qwen2.5-7B-Instruct",
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "type": "local",
        "vram_gb": 16,
        "notes": "Phase 2 robustness evaluation.",
    },
]

# ---------------------------------------------------------------------------
# Inference Settings
# ---------------------------------------------------------------------------

# Maximum tokens for model generation (MMLU answers are short)
MAX_NEW_TOKENS = 64
# Temperature for generation (0.0 = greedy/deterministic)
TEMPERATURE = 0.0
# Batch size for inference (adjust based on available VRAM)
INFERENCE_BATCH_SIZE = 4
# Timeout per question in seconds
INFERENCE_TIMEOUT = 30

# ---------------------------------------------------------------------------
# MMLU Prompt Template
# ---------------------------------------------------------------------------
# Standard MMLU few-shot format. The model must output A, B, C, or D.

MMLU_PROMPT_TEMPLATE = """The following is a multiple choice question. Answer with only the letter (A, B, C, or D) of the correct choice.

Question: {question}

A) {choice_a}
B) {choice_b}
C) {choice_c}
D) {choice_d}

Answer:"""

# Map of answer index (0-3) to letter
ANSWER_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}
LETTER_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3}

# ---------------------------------------------------------------------------
# Hardware Guidance
# ---------------------------------------------------------------------------

HARDWARE_NOTES = """
HARDWARE REQUIREMENTS:
━━━━━━━━━━━━━━━━━━━━━
Step 1 (build_benchmark_dataset.py):
  - Runs the perturbation engines (SBERT + NLI validation)
  - Needs: ~4 GB VRAM (or CPU, just slower)
  - Your LAPTOP is fine for this step.

Step 2 (run_inference.py):
  - Loads 7B-8B parameter LLMs for inference
  - Needs: 14-16 GB VRAM (NVIDIA GPU)
  - USE YOUR LAB SYSTEM for this step.
  - Phi-3 Mini (3.8B) may work on a 8GB GPU.

Step 3 (calculate_metrics.py):
  - Pure Python computation, no GPU needed.
  - Your LAPTOP is fine.
"""
