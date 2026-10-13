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

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
TRAIN_FILE = "benchmark/data/phase2_syntactic_train.json"
OUTPUT_DIR = "benchmark/models/qwen2.5-7b-syntactic-qlora-v2"

MAX_LENGTH = 768

print("=" * 70)
print("QWEN2.5-7B PAIRED CONSISTENCY QLoRA")
print("=" * 70)

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Training examples: {len(data)}")
print(f"Training file: {TRAIN_FILE}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def get_field(example, *names):
    for name in names:
        if name in example:
            return example[name]
    raise KeyError(f"Missing fields: {names}")


def build_prompt(question, choices):
    choices_text = "\n".join(
        f"{chr(65 + i)}. {choice}"
        for i, choice in enumerate(choices)
    )

    messages = [
        {
            "role": "system",
            "content": "Answer the multiple-choice question. Respond with only the answer letter."
        },
        {
            "role": "user",
            "content": f"{question}\n\n{choices_text}"
        }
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
    choices = get_field(example, "choices")
    answer = get_field(example, "answer_letter")

    original_question = get_field(
        example,
        "original_question",
        "question",
    )

    perturbed_question = get_field(
        example,
        "perturbed_question",
    )

    original = encode(
        original_question,
        choices,
        answer,
    )

    perturbed = encode(
        perturbed_question,
        choices,
        answer,
    )

    return {
        "original_input_ids": original["input_ids"],
        "original_attention_mask": original["attention_mask"],
        "original_labels": original["labels"],
        "perturbed_input_ids": perturbed["input_ids"],
        "perturbed_attention_mask": perturbed["attention_mask"],
        "perturbed_labels": perturbed["labels"],
    }


dataset = Dataset.from_list(data)

tokenized_dataset = dataset.map(
    format_example,
    remove_columns=dataset.column_names,
)

print(f"Paired examples: {len(tokenized_dataset)}")


class ConsistencyTrainer(Trainer):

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

        perturbed_input_ids = inputs["perturbed_input_ids"]
        perturbed_attention_mask = inputs["perturbed_attention_mask"]
        perturbed_labels = inputs["perturbed_labels"]

        original_outputs = model(
            input_ids=original_input_ids,
            attention_mask=original_attention_mask,
            labels=original_labels,
        )

        perturbed_outputs = model(
            input_ids=perturbed_input_ids,
            attention_mask=perturbed_attention_mask,
            labels=perturbed_labels,
        )

        answer_loss = (
            original_outputs.loss +
            perturbed_outputs.loss
        ) / 2.0

        orig_label_row = original_labels[0]
        pert_label_row = perturbed_labels[0]

        orig_answer_pos = (
            (orig_label_row != -100)
            .nonzero(as_tuple=True)[0][0]
            .item()
        )

        pert_answer_pos = (
            (pert_label_row != -100)
            .nonzero(as_tuple=True)[0][0]
            .item()
        )

        original_answer_logits = original_outputs.logits[
            :, orig_answer_pos - 1, :
        ]

        perturbed_answer_logits = perturbed_outputs.logits[
            :, pert_answer_pos - 1, :
        ]

        true_answer_token_id = orig_label_row[
            orig_answer_pos
        ].item()

        original_pred_token_id = original_answer_logits.argmax(
            dim=-1
        ).item()

        original_probs = torch.softmax(
            original_answer_logits,
            dim=-1,
        )

        perturbed_log_probs = torch.log_softmax(
            perturbed_answer_logits,
            dim=-1,
        )

        consistency_loss = torch.nn.functional.kl_div(
            perturbed_log_probs,
            original_probs.detach(),
            reduction="batchmean",
        )

        consistency_weight = (
            0.1
            if original_pred_token_id == true_answer_token_id
            else 0.0
        )

        loss = answer_loss + consistency_weight * consistency_loss

        if return_outputs:
            return loss, {
                "original": original_outputs,
                "perturbed": perturbed_outputs,
            }

        return loss

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("\nLoading Qwen2.5-7B-Instruct in 4-bit...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

model.config.use_cache = False

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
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
    lora_config,
)

model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_steps=20,
    weight_decay=0.01,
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

trainer = ConsistencyTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

print("\nStarting paired consistency QLoRA training...\n")

trainer.train()

print("\nSaving QLoRA adapter...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 70)
print("QLORA TRAINING COMPLETE")
print("=" * 70)
print(f"Adapter saved to: {OUTPUT_DIR}")