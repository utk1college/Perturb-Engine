import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "benchmark" / "data" / "test_suite_v2.json"
OUTPUT_DIR = ROOT / "benchmark" / "models" / "phi3-mini-syntactic-qlora"

MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"

MAX_LENGTH = 1024
SYNTACTIC_WEIGHT = 1.5

EPOCHS = 3
LEARNING_RATE = 1e-4
BATCH_SIZE = 1
GRAD_ACCUMULATION = 8

SEED = 42


# ============================================================
# DATASET
# ============================================================

def format_choices(choices):
    """Support choices stored as either a list or a dictionary."""
    if isinstance(choices, dict):
        return "\n".join(
            f"{key}. {value}" for key, value in choices.items()
        )

    if isinstance(choices, list):
        return "\n".join(
            f"{chr(65 + i)}. {choice}"
            for i, choice in enumerate(choices)
        )

    raise ValueError(f"Unsupported choices format: {type(choices)}")


def make_prompt(question, choices):
    return (
        "<|user|>\n"
        "Answer the following multiple-choice question. "
        "Return only the correct option letter.\n\n"
        f"Question: {question}\n"
        f"Options:\n{format_choices(choices)}\n\n"
        "Answer:<|end|>\n"
        "<|assistant|>\n"
    )


class PerturbationDataset(Dataset):
    def __init__(self, examples, tokenizer):
        self.items = []

        for example in examples:
            question = example.get("question")
            choices = example.get("choices")
            answer = example.get("answer_letter")

            if not question or choices is None or answer is None:
                continue

            answer = str(answer).strip().upper()
            if answer not in {"A", "B", "C", "D", "E", "F"}:
                continue

            # Original question: weight 1.0
            self.add_item(
                question, choices, answer, 1.0, tokenizer
            )

            # Syntactically perturbed question: weight 1.5
            perturbations = example.get("perturbations", {})
            syntactic = perturbations.get("syntactic", {})
            perturbed_question = syntactic.get("perturbed_question")

            if perturbed_question:
                self.add_item(
                    perturbed_question,
                    choices,
                    answer,
                    SYNTACTIC_WEIGHT,
                    tokenizer,
                )

    def add_item(self, question, choices, answer, weight, tokenizer):
        prompt = make_prompt(question, choices)

        # Calculate training loss only on the answer.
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

        input_ids = input_ids[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

        if not any(label != -100 for label in labels):
            return

        self.items.append({
            "input_ids": input_ids,
            "labels": labels,
            "weight": weight,
        })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class WeightedCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        max_len = max(len(item["input_ids"]) for item in batch)

        input_ids = []
        attention_mask = []
        labels = []
        weights = []

        for item in batch:
            padding = max_len - len(item["input_ids"])

            input_ids.append(
                item["input_ids"]
                + [self.tokenizer.pad_token_id] * padding
            )

            attention_mask.append(
                [1] * len(item["input_ids"]) + [0] * padding
            )

            labels.append(item["labels"] + [-100] * padding)
            weights.append(item["weight"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float32),
        }


# ============================================================
# WEIGHTED TRAINER
# ============================================================

class WeightedTrainer(Trainer):
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        weights = inputs.pop("weights")
        labels = inputs["labels"]

        outputs = model(**inputs)
        logits = outputs.logits

        # Standard causal language-model next-token prediction.
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        token_losses = F.cross_entropy(
            shift_logits.transpose(1, 2),
            shift_labels,
            reduction="none",
            ignore_index=-100,
        )

        valid_tokens = (shift_labels != -100).float()

        per_example_loss = (
            (token_losses * valid_tokens).sum(dim=1)
            / valid_tokens.sum(dim=1).clamp(min=1)
        )

        weights = weights.to(per_example_loss.device)

        loss = (per_example_loss * weights).sum() / weights.sum()

        return (loss, outputs) if return_outputs else loss


# ============================================================
# MAIN
# ============================================================

def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. This QLoRA script requires "
            "a compatible GPU; CPU training is not configured."
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    torch.manual_seed(SEED)

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    examples = data["test_suite"]

    print(f"Loaded {len(examples)} original questions.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        attn_implementation="eager",
        trust_remote_code=False,
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "qkv_proj",
            "o_proj",
            "gate_up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = PerturbationDataset(examples, tokenizer)

    if len(train_dataset) == 0:
        raise ValueError(
            "No usable training examples were created. "
            "Check the dataset fields and perturbation schema."
        )

    print(f"Training examples: {len(train_dataset)}")
    print(f"Adapter output: {OUTPUT_DIR}")

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,

        # Compatibility replacement for warmup_ratio=0.03.
        warmup_steps=10,

        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        optim="paged_adamw_8bit",
        fp16=(compute_dtype == torch.float16),
        bf16=(compute_dtype == torch.bfloat16),
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        seed=SEED,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=WeightedCollator(tokenizer),
    )

    trainer.train()

    # Save the final adapter and tokenizer.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nFine-tuning completed.")
    print(f"Adapter saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()