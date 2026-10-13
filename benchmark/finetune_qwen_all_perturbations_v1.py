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
TRAIN_FILE = "benchmark/data/test_suite_v2.json"
BASELINE_FILE = "benchmark/results/inference_results_v2_qwen2.5-7b.json"
OUTPUT_DIR = "benchmark/models/qwen2.5-7b-all-perturbations-qlora-v2"

MAX_LENGTH = 768
CONSISTENCY_WEIGHT = 0.1
PERTURBED_WEIGHT = 1.0
HARD_WEIGHT = 1.0
AXES = ["lexical", "syntactic", "pragmatic"]

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    raw = json.load(f)

with open(BASELINE_FILE, "r", encoding="utf-8") as f:
    baseline_raw = json.load(f)

data = raw["test_suite"] if isinstance(raw, dict) and "test_suite" in raw else raw
baseline = baseline_raw["results"] if isinstance(baseline_raw, dict) and "results" in baseline_raw else baseline_raw
baseline_by_id = {str(x["id"]): x for x in baseline}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def get_field(example, *names):
    for name in names:
        if name in example:
            return example[name]
    raise KeyError(f"Missing fields: {names}")

def get_perturbed_question(example, axis):
    for name in [
        f"{axis}_perturbed_question",
        f"{axis}_question",
    ]:
        if name in example:
            return example[name]

    for container_name in ["perturbations"]:
        container = example.get(container_name)
        if isinstance(container, dict) and axis in container:
            item = container[axis]
            if isinstance(item, dict):
                for name in ["perturbed_question", "question"]:
                    if name in item:
                        return item[name]

    item = example.get(axis)
    if isinstance(item, dict):
        for name in ["perturbed_question", "question"]:
            if name in item:
                return item[name]

    raise KeyError(f"Missing {axis} perturbation")

def build_prompt(question, choices):
    choices_text = "\n".join(
        f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)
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
    prompt_ids = tokenizer(
        build_prompt(question, choices),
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

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }

def format_example(example):
    question = get_field(example, "original_question", "question")
    choices = get_field(example, "choices")
    answer = get_field(example, "answer_letter")

    base = baseline_by_id[str(example["id"])]
    original_correct = bool(base["responses"]["original"]["correct"])

    original = encode(question, choices, answer)

    output = {
        "original_input_ids": original["input_ids"],
        "original_attention_mask": original["attention_mask"],
        "original_labels": original["labels"],
        "baseline_original_correct": original_correct,
    }

    for axis in ["lexical", "syntactic", "pragmatic"]:
        perturbed = encode(
            get_perturbed_question(example, axis),
            choices,
            answer,
        )

        output[f"{axis}_input_ids"] = perturbed["input_ids"]
        output[f"{axis}_attention_mask"] = perturbed["attention_mask"]
        output[f"{axis}_labels"] = perturbed["labels"]
        output[f"{axis}_baseline_correct"] = bool(
            base["responses"][axis]["correct"]
        )

    return output

dataset = Dataset.from_list(data)

tokenized_dataset = dataset.map(
    format_example,
    remove_columns=dataset.column_names,
)

class PerturbationTrainer(Trainer):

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

        baseline_original_correct = bool(
            inputs["baseline_original_correct"][0]
        )

        original_outputs = model(
            input_ids=original_input_ids,
            attention_mask=original_attention_mask,
            labels=original_labels,
        )

        orig_answer_pos = (
            (original_labels[0] != -100)
            .nonzero(as_tuple=True)[0][0]
            .item()
        )

        original_answer_logits = original_outputs.logits[
            :, orig_answer_pos - 1, :
        ]

        choice_indices = torch.tensor(
            [tokenizer.convert_tokens_to_ids(chr(65 + i)) for i in range(4)],
            device=original_answer_logits.device,
            dtype=torch.long,
        )

        original_choice_logits = original_answer_logits.index_select(
            -1,
            choice_indices,
        )

        answer_losses = [original_outputs.loss]
        consistency_losses = []

        for axis in AXES:
            axis_outputs = model(
                input_ids=inputs[f"{axis}_input_ids"],
                attention_mask=inputs[f"{axis}_attention_mask"],
                labels=inputs[f"{axis}_labels"],
            )

            axis_labels = inputs[f"{axis}_labels"]

            axis_answer_pos = (
                (axis_labels[0] != -100)
                .nonzero(as_tuple=True)[0][0]
                .item()
            )

            axis_answer_logits = axis_outputs.logits[
                :, axis_answer_pos - 1, :
            ]

            axis_baseline_correct = bool(
                inputs[f"{axis}_baseline_correct"][0]
            )

            weight = HARD_WEIGHT if (
                baseline_original_correct and not axis_baseline_correct
            ) else PERTURBED_WEIGHT

            answer_losses.append(weight * axis_outputs.loss)

            if baseline_original_correct:
                axis_choice_logits = axis_answer_logits.index_select(
                    -1,
                    choice_indices,
                )

                consistency_losses.append(
                    torch.nn.functional.kl_div(
                        torch.log_softmax(axis_choice_logits, dim=-1),
                        torch.softmax(
                            original_choice_logits.detach(),
                            dim=-1,
                        ),
                        reduction="batchmean",
                    )
                )

        answer_loss = torch.stack(answer_losses).mean()

        if consistency_losses:
            consistency_loss = torch.stack(consistency_losses).mean()
        else:
            consistency_loss = torch.zeros(
                (),
                device=original_outputs.loss.device,
                dtype=original_outputs.loss.dtype,
            )

        loss = answer_loss + CONSISTENCY_WEIGHT * consistency_loss

        if return_outputs:
            return loss, {"original": original_outputs}

        return loss

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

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
    save_strategy="steps",
    save_steps=1,
    save_total_limit=None,
    bf16=True,
    fp16=False,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    max_grad_norm=1.0,
    report_to="none",
    remove_unused_columns=False,
)

trainer = PerturbationTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

trainer.train()

log_history = trainer.state.log_history
loss_entries = [
    entry for entry in log_history
    if "loss" in entry and "step" in entry
]

if not loss_entries:
    raise RuntimeError("No training loss entries were recorded.")

best_entry = min(loss_entries, key=lambda x: x["loss"])
best_step = int(best_entry["step"])
best_loss = float(best_entry["loss"])
best_checkpoint = Path(OUTPUT_DIR) / f"checkpoint-{best_step}"

if not best_checkpoint.exists():
    raise FileNotFoundError(
        f"Best checkpoint not found: {best_checkpoint}"
    )

trainer._load_from_checkpoint(str(best_checkpoint))
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"Best step: {best_step}")
print(f"Best training loss: {best_loss:.6f}")
print(f"Adapter saved to: {OUTPUT_DIR}")
