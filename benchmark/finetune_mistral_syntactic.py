"""
Mistral-only QLoRA fine-tuning.
Uses Phase 1 original prompts and validated syntactic perturbations.
Syntactic examples are weighted 2x.
Does not read or modify Phase 2.
"""

import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "benchmark" / "data" / "test_suite_v2.json"
OUTPUT_DIR = ROOT / "benchmark" / "models" / "mistral-7b-syntactic-qlora"
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"

SEED = 42
MAX_LENGTH = 768
LEARNING_RATE = 5e-5
EPOCHS = 2
BATCH_SIZE = 1
GRAD_ACCUMULATION = 8


def load_examples():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    with DATA_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    entries = payload.get("test_suite") if isinstance(payload, dict) else payload

    if not isinstance(entries, list) or len(entries) != 500:
        raise ValueError(
            "Expected exactly 500 Phase 1 entries under 'test_suite'."
        )

    originals = []
    syntactic = []

    for i, entry in enumerate(entries):
        prompt = entry.get("original_prompt")
        answer = str(entry.get("answer_letter", "")).strip().upper()

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Entry {i}: original_prompt is missing.")

        if answer not in {"A", "B", "C", "D"}:
            raise ValueError(f"Entry {i}: invalid answer_letter {answer!r}.")

        originals.append((prompt.strip(), answer))

        perturbation = entry.get("perturbations", {}).get("syntactic", {})
        perturbed_prompt = perturbation.get("perturbed_prompt")

        if perturbation.get("validated") is True:
            if not isinstance(perturbed_prompt, str) or not perturbed_prompt.strip():
                raise ValueError(
                    f"Entry {i}: validated syntactic prompt is empty."
                )
            syntactic.append((perturbed_prompt.strip(), answer))

    if len(syntactic) != 500:
        raise ValueError(
            f"Expected 500 validated syntactic examples, found {len(syntactic)}."
        )

    # Original prompts appear once; syntactic prompts appear twice.
    examples = originals + syntactic + syntactic
    random.Random(SEED).shuffle(examples)

    print(f"Original examples: {len(originals)}")
    print(f"Validated syntactic examples: {len(syntactic)}")
    print(f"Total weighted examples: {len(examples)}")

    return examples


def encode_example(prompt, answer, tokenizer, index):
    user_messages = [{"role": "user", "content": prompt}]
    full_messages = user_messages + [
        {"role": "assistant", "content": answer}
    ]

    prompt_text = tokenizer.apply_chat_template(
        user_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if not full_text.startswith(prompt_text):
        raise ValueError(
            f"Chat-template boundary mismatch at example {index}. "
            "Stopping before training to prevent incorrect loss masking."
        )

    boundary = len(prompt_text)

    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )

    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    answer_positions = [
        i
        for i, (start, end) in enumerate(offsets)
        if start >= boundary and end > start
    ]

    if not answer_positions:
        raise ValueError(f"No answer tokens found at example {index}.")

    # Keep the answer and its EOS when truncating long prompts.
    if len(input_ids) > MAX_LENGTH:
        first_answer_token = answer_positions[0]
        start_at = max(0, len(input_ids) - MAX_LENGTH)
        start_at = min(start_at, first_answer_token)

        input_ids = input_ids[start_at:]
        offsets = offsets[start_at:]

        if len(input_ids) > MAX_LENGTH:
            input_ids = input_ids[-MAX_LENGTH:]
            offsets = offsets[-MAX_LENGTH:]

    labels = []

    for token_id, (start, end) in zip(input_ids, offsets):
        if start >= boundary and end > start:
            labels.append(token_id)
        else:
            labels.append(-100)

    if not any(label != -100 for label in labels):
        raise ValueError(
            f"No supervised answer tokens remain at example {index}."
        )

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    examples = load_examples()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for answer-only loss masking."
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # Tokenize and validate all examples before loading the model.
    records = [
        encode_example(prompt, answer, tokenizer, i)
        for i, (prompt, answer) in enumerate(examples)
    ]

    train_dataset = Dataset.from_list(records)

    print(f"Tokenized examples: {len(train_dataset)}")
    print(
        "Supervised tokens in first example:",
        sum(token != -100 for token in records[0]["labels"]),
    )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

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

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )

    checkpoint_dir = OUTPUT_DIR / "checkpoints"

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        learning_rate=LEARNING_RATE,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        optim="paged_adamw_8bit",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        warmup_steps=10,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=SEED,
        data_seed=SEED,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    trainer.train()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Adapter saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()