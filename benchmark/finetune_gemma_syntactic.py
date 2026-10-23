import json
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from transformers import set_seed

set_seed(42)

# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "google/gemma-7b-it"

TRAIN_FILE = "benchmark/data/test_suite_v2.json"

OUTPUT_DIR = "benchmark/models/gemma-7b-syntactic-qlora"

MAX_LENGTH = 512

# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("=" * 70)
print("GEMMA-7B QLoRA SYNTACTIC ROBUSTNESS FINE-TUNING")
print("=" * 70)

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    dataset_json = json.load(f)

data = dataset_json["test_suite"]

print(f"Training examples: {len(data)}")
print(f"Training file: {TRAIN_FILE}")

# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ============================================================
# PREPARE TRAINING EXAMPLES
# ============================================================

def build_prompt(question, choices):

    choices_text = "\n".join(
        f"{chr(65 + i)}. {choice}"
        for i, choice in enumerate(choices)
    )

    prompt_messages = [
        {
            "role": "user",
            "content": (
                "Answer the multiple-choice question. "
                "Respond with only the answer letter.\n\n"
                f"{question}\n\n{choices_text}"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    return prompt


def tokenize_example(question, choices, answer):

    prompt = build_prompt(
        question,
        choices
    )

    answer_text = answer + tokenizer.eos_token

    prompt_tokens = tokenizer(
        prompt,
        add_special_tokens=False
    )

    answer_tokens = tokenizer(
        answer_text,
        add_special_tokens=False
    )

    input_ids = (
        prompt_tokens["input_ids"]
        + answer_tokens["input_ids"]
    )

    attention_mask = [1] * len(input_ids)

    labels = (
        [-100] * len(prompt_tokens["input_ids"])
        + answer_tokens["input_ids"]
    )

    input_ids = input_ids[:MAX_LENGTH]
    attention_mask = attention_mask[:MAX_LENGTH]
    labels = labels[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def format_example(example):

    question = example["question"]

    choices = example["choices"]

    answer = example["answer_letter"]

    syntactic_question = (
        example["perturbations"]
        ["syntactic"]
        ["perturbed_question"]
    )

    original = tokenize_example(
        question,
        choices,
        answer
    )

    syntactic = tokenize_example(
        syntactic_question,
        choices,
        answer
    )

    return {
        "original_input_ids": original["input_ids"],
        "original_attention_mask": original["attention_mask"],
        "original_labels": original["labels"],

        "syntactic_input_ids": syntactic["input_ids"],
        "syntactic_attention_mask": syntactic["attention_mask"],
        "syntactic_labels": syntactic["labels"],
    }


dataset = Dataset.from_list(data)

tokenized_dataset = dataset.map(
    format_example,
    remove_columns=dataset.column_names,
)

print(f"Tokenized examples: {len(tokenized_dataset)}")

# ============================================================
# DATA COLLATOR
# ============================================================

class PairedDataCollator:

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def pad(self, sequences, padding_value):

        max_length = max(
            len(sequence)
            for sequence in sequences
        )

        return [
            sequence
            + [padding_value] * (
                max_length - len(sequence)
            )
            for sequence in sequences
        ]

    def __call__(self, features):

        original_input_ids = self.pad(
            [
                feature["original_input_ids"]
                for feature in features
            ],
            self.tokenizer.pad_token_id
        )

        original_attention_mask = self.pad(
            [
                feature["original_attention_mask"]
                for feature in features
            ],
            0
        )

        original_labels = self.pad(
            [
                feature["original_labels"]
                for feature in features
            ],
            -100
        )

        syntactic_input_ids = self.pad(
            [
                feature["syntactic_input_ids"]
                for feature in features
            ],
            self.tokenizer.pad_token_id
        )

        syntactic_attention_mask = self.pad(
            [
                feature["syntactic_attention_mask"]
                for feature in features
            ],
            0
        )

        syntactic_labels = self.pad(
            [
                feature["syntactic_labels"]
                for feature in features
            ],
            -100
        )

        return {
            "original_input_ids": torch.tensor(
                original_input_ids,
                dtype=torch.long
            ),

            "original_attention_mask": torch.tensor(
                original_attention_mask,
                dtype=torch.long
            ),

            "original_labels": torch.tensor(
                original_labels,
                dtype=torch.long
            ),

            "syntactic_input_ids": torch.tensor(
                syntactic_input_ids,
                dtype=torch.long
            ),

            "syntactic_attention_mask": torch.tensor(
                syntactic_attention_mask,
                dtype=torch.long
            ),

            "syntactic_labels": torch.tensor(
                syntactic_labels,
                dtype=torch.long
            ),
        }

# ============================================================
# 4-BIT QLoRA CONFIG
# ============================================================

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# ============================================================
# LOAD 4-BIT MODEL
# ============================================================

print("\nLoading Gemma-7B-It in 4-bit...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

model.config.use_cache = False

# ============================================================
# PREPARE MODEL FOR QLoRA
# ============================================================

model = prepare_model_for_kbit_training(model)

# ============================================================
# LoRA CONFIG
# ============================================================

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,

    bias="none",

    task_type="CAUSAL_LM",

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

model = get_peft_model(
    model,
    lora_config
)

model.print_trainable_parameters()

# ============================================================
# PAIRED SYNTACTIC TRAINER
# ============================================================

class SyntacticTrainer(Trainer):

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None
    ):

        original_input_ids = inputs.pop(
            "original_input_ids"
        )

        original_attention_mask = inputs.pop(
            "original_attention_mask"
        )

        original_labels = inputs.pop(
            "original_labels"
        )

        syntactic_input_ids = inputs.pop(
            "syntactic_input_ids"
        )

        syntactic_attention_mask = inputs.pop(
            "syntactic_attention_mask"
        )

        syntactic_labels = inputs.pop(
            "syntactic_labels"
        )

        original_outputs = model(
            input_ids=original_input_ids,
            attention_mask=original_attention_mask,
            labels=original_labels,
        )

        syntactic_outputs = model(
            input_ids=syntactic_input_ids,
            attention_mask=syntactic_attention_mask,
            labels=syntactic_labels,
        )

        original_loss = original_outputs.loss

        syntactic_loss = syntactic_outputs.loss

        loss = (
            0.5 * original_loss
            + 0.5 * syntactic_loss
        )

        if return_outputs:
            return loss, {
                "original": original_outputs,
                "syntactic": syntactic_outputs,
            }

        return loss

# ============================================================
# TRAINING
# ============================================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    logging_steps=10,

    save_strategy="epoch",

    bf16=True,

    fp16=False,

    gradient_checkpointing=True,

    optim="paged_adamw_8bit",

    report_to="none",

    remove_unused_columns=False,
)

trainer = SyntacticTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=PairedDataCollator(tokenizer),
)

# ============================================================
# TRAIN
# ============================================================

print("\nStarting Gemma SYNTACTIC QLoRA fine-tuning...\n")

trainer.train()

# ============================================================
# SAVE LoRA ADAPTER
# ============================================================

print("\nSaving QLoRA adapter...")

trainer.save_model(OUTPUT_DIR)

tokenizer.save_pretrained(
    OUTPUT_DIR
)

print("\n" + "=" * 70)
print("GEMMA SYNTACTIC QLoRA FINE-TUNING COMPLETE")
print("=" * 70)

print(f"Adapter saved to: {OUTPUT_DIR}")