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

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

TRAIN_FILE = "benchmark/data/phase2_syntactic_train.json"

OUTPUT_DIR = "benchmark/models/mistral-7b-syntactic-qlora"

MAX_LENGTH = 512

# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("=" * 70)
print("MISTRAL-7B QLoRA SYNTACTIC FINE-TUNING")
print("=" * 70)

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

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

def format_example(example):

    question = example["perturbed_question"]
    choices = example["choices"]
    answer = example["answer_letter"]

    choices_text = "\n".join(
        f"{chr(65 + i)}. {choice}"
        for i, choice in enumerate(choices)
    )

    prompt_messages = [
        {
            "role": "system",
            "content": (
                "Answer the multiple-choice question. "
                "Respond with only the answer letter."
            )
        },
        {
            "role": "user",
            "content": f"{question}\n\n{choices_text}"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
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
        prompt_tokens["input_ids"] +
        answer_tokens["input_ids"]
    )

    attention_mask = [1] * len(input_ids)

    # Loss only on the answer, not the prompt.
    labels = (
        [-100] * len(prompt_tokens["input_ids"]) +
        answer_tokens["input_ids"]
    )

    input_ids = input_ids[:MAX_LENGTH]
    attention_mask = attention_mask[:MAX_LENGTH]
    labels = labels[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


dataset = Dataset.from_list(data)

tokenized_dataset = dataset.map(
    format_example,
    remove_columns=dataset.column_names,
)

print(f"Tokenized examples: {len(tokenized_dataset)}")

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

print("\nLoading Mistral-7B-Instruct-v0.3 in 4-bit...")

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

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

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

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# ============================================================
# TRAIN
# ============================================================

print("\nStarting QLoRA fine-tuning...\n")

trainer.train()

# ============================================================
# SAVE LoRA ADAPTER
# ============================================================

print("\nSaving QLoRA adapter...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 70)
print("MISTRAL QLoRA FINE-TUNING COMPLETE")
print("=" * 70)
print(f"Adapter saved to: {OUTPUT_DIR}")