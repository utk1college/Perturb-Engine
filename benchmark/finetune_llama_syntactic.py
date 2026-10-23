import json
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    set_seed,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

set_seed(42)

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
TRAIN_FILE = "benchmark/data/test_suite_v2.json"
OUTPUT_DIR = "benchmark/models/llama3.1-8b-syntactic-qlora"

MAX_LENGTH = 512
SYNTACTIC_WEIGHT = 2.0
ORIGINAL_WEIGHT = 1.0

print("=" * 70)
print("LLAMA-3.1-8B SYNTACTIC QLoRA")
print("=" * 70)

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)["test_suite"]

print(f"Training source examples: {len(data)}")
print(f"Training file: {TRAIN_FILE}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def build_prompt(question, choices):
    choices_text = "\n".join(
        f"{chr(65 + i)}. {choice}"
        for i, choice in enumerate(choices)
    )

    messages = [
        {
            "role": "system",
            "content": "Answer the multiple-choice question. Respond with only the answer letter.",
        },
        {
            "role": "user",
            "content": f"{question}\n\n{choices_text}",
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def encode(question, choices, answer):
    prompt = build_prompt(question, choices)

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]

    answer_ids = tokenizer(
        answer + tokenizer.eos_token,
        add_special_tokens=False,
    )["input_ids"]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids

    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def format_example(example):
    choices = example["choices"]
    answer = example["answer_letter"]

    original = encode(
        example["question"],
        choices,
        answer,
    )

    syntactic = encode(
        example["perturbations"]["syntactic"]["perturbed_question"],
        choices,
        answer,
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

print(f"Paired training examples: {len(tokenized_dataset)}")


class SyntacticTrainer(Trainer):

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        original_input_ids = inputs["original_input_ids"]
        original_attention_mask = inputs["original_attention_mask"]
        original_labels = inputs["original_labels"]

        syntactic_input_ids = inputs["syntactic_input_ids"]
        syntactic_attention_mask = inputs["syntactic_attention_mask"]
        syntactic_labels = inputs["syntactic_labels"]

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

        loss = (
            ORIGINAL_WEIGHT * original_outputs.loss
            + SYNTACTIC_WEIGHT * syntactic_outputs.loss
        ) / (ORIGINAL_WEIGHT + SYNTACTIC_WEIGHT)

        if return_outputs:
            return loss, {
                "original": original_outputs,
                "syntactic": syntactic_outputs,
            }

        return loss


bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("\nLoading Llama-3.1-8B-Instruct in 4-bit...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

model.config.use_cache = False

model = prepare_model_for_kbit_training(model)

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

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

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
    max_grad_norm=1.0,
    report_to="none",
    remove_unused_columns=False,
)

trainer = SyntacticTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

print("\nStarting syntactic QLoRA fine-tuning...\n")

trainer.train()

print("\nSaving QLoRA adapter...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 70)
print("LLAMA SYNTACTIC QLoRA FINE-TUNING COMPLETE")
print("=" * 70)
print(f"Adapter saved to: {OUTPUT_DIR}")