import json
import torch
import torch.nn.functional as F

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

# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

TRAIN_FILE = "benchmark/data/test_suite_v2.json"

OUTPUT_DIR = "benchmark/models/phi3-mini-syntactic-qlora"

MAX_LENGTH = 2048

CONSISTENCY_WEIGHT = 1.0

# ============================================================
# LOAD TRAINING DATA (Phase 1): one original + syntactic PAIR per question
# Prompts are the suite's own original_prompt / perturbed_prompt strings,
# so the training prompt is identical to the inference prompt.
# ============================================================

print("=" * 70)
print("PHI-3-MINI PAIRED CONSISTENCY QLoRA")
print("=" * 70)

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    suite = json.load(f)["test_suite"]

pairs = [
    {
        "original_prompt": item["original_prompt"],
        "syntactic_prompt": item["perturbations"]["syntactic"]["perturbed_prompt"],
        "answer": item["answer_letter"],
    }
    for item in suite
]

print(f"Paired training examples: {len(pairs)}")
print(f"Training file: {TRAIN_FILE}")

# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=False,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Token ids for the answer letters, tokenized exactly as the labels are.
LETTER_IDS = [
    tokenizer(letter + tokenizer.eos_token, add_special_tokens=False)["input_ids"][0]
    for letter in "ABCD"
]
print("Letter token ids:", LETTER_IDS, [tokenizer.decode([i]) for i in LETTER_IDS])

# ============================================================
# ENCODING (single user message, no system role, same as inference)
# ============================================================

def encode(user_prompt, answer):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    answer_ids = tokenizer(
        answer + tokenizer.eos_token,
        add_special_tokens=False,
    )["input_ids"]

    input_ids = prompt_ids + answer_ids

    # Loss only on the answer letter + EOS, not the prompt.
    labels = [-100] * len(prompt_ids) + answer_ids

    # Logit index that predicts the first answer token.
    answer_position = len(prompt_ids) - 1

    return input_ids, labels, answer_position


def format_example(example):
    o_ids, o_labels, o_pos = encode(example["original_prompt"], example["answer"])
    s_ids, s_labels, s_pos = encode(example["syntactic_prompt"], example["answer"])

    return {
        "o_input_ids": o_ids,
        "o_attention_mask": [1] * len(o_ids),
        "o_labels": o_labels,
        "o_pos": o_pos,
        "s_input_ids": s_ids,
        "s_attention_mask": [1] * len(s_ids),
        "s_labels": s_labels,
        "s_pos": s_pos,
        "answer_index": ord(example["answer"]) - ord("A"),
    }


dataset = Dataset.from_list(pairs)

tokenized_dataset = dataset.map(
    format_example,
    remove_columns=dataset.column_names,
)

before = len(tokenized_dataset)
tokenized_dataset = tokenized_dataset.filter(
    lambda x: len(x["o_input_ids"]) <= MAX_LENGTH
    and len(x["s_input_ids"]) <= MAX_LENGTH
)
print(
    f"Tokenized pairs: {len(tokenized_dataset)} "
    f"(dropped {before - len(tokenized_dataset)} over-length)"
)

print("\n--- Sample original sequence (prompt + answer) ---")
print(repr(tokenizer.decode(tokenized_dataset[0]["o_input_ids"])))
print("--- Sample syntactic sequence (prompt + answer) ---")
print(repr(tokenizer.decode(tokenized_dataset[0]["s_input_ids"])))
print("--- Tokens the loss is computed on ---")
print(repr(tokenizer.decode(
    [t for t in tokenized_dataset[0]["o_labels"] if t != -100]
)))

# ============================================================
# TRAINER: answer CE on both phrasings + consistency term.
# The weaker of the two answers (lower probability on the true letter)
# is pulled toward the stronger one over the 4 letter logits. The
# teacher side is detached, so a wrong answer is never reinforced.
# ============================================================

class PairedConsistencyTrainer(Trainer):

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        o_out = model(
            input_ids=inputs["o_input_ids"],
            attention_mask=inputs["o_attention_mask"],
            labels=inputs["o_labels"],
        )

        s_out = model(
            input_ids=inputs["s_input_ids"],
            attention_mask=inputs["s_attention_mask"],
            labels=inputs["s_labels"],
        )

        answer_loss = (o_out.loss + s_out.loss) / 2.0

        letter_ids = torch.tensor(LETTER_IDS, device=o_out.logits.device)

        o_pos = int(inputs["o_pos"][0])
        s_pos = int(inputs["s_pos"][0])
        target = int(inputs["answer_index"][0])

        o_letter = o_out.logits[0, o_pos, :].index_select(-1, letter_ids).float()
        s_letter = s_out.logits[0, s_pos, :].index_select(-1, letter_ids).float()

        o_logp = F.log_softmax(o_letter, dim=-1)
        s_logp = F.log_softmax(s_letter, dim=-1)

        if o_logp[target] >= s_logp[target]:
            teacher_logp, student_logp = o_logp.detach(), s_logp
        else:
            teacher_logp, student_logp = s_logp.detach(), o_logp

        consistency = F.kl_div(
            student_logp,
            teacher_logp,
            log_target=True,
            reduction="sum",
        )

        loss = answer_loss + CONSISTENCY_WEIGHT * consistency

        if return_outputs:
            return loss, {"original": o_out, "syntactic": s_out}

        return loss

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

print("\nLoading Phi-3-mini in 4-bit...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=False,
    attn_implementation="eager",
)

model.config.use_cache = False

# ============================================================
# PREPARE MODEL FOR QLoRA
# ============================================================

model = prepare_model_for_kbit_training(model)

# ============================================================
# LoRA CONFIG
# Phi-3 uses fused projections: qkv_proj and gate_up_proj.
# ============================================================

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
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

# ============================================================
# TRAINING
# 1 epoch, lr 1e-4. Each step = 4 pairs (8 sequences), 125 steps.
# ============================================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=1,

    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,

    learning_rate=1e-4,

    logging_steps=10,

    save_strategy="epoch",
    save_total_limit=1,

    bf16=True,
    fp16=False,

    gradient_checkpointing=True,

    optim="paged_adamw_8bit",

    report_to="none",

    remove_unused_columns=False,

    seed=42,
    data_seed=42,
)

trainer = PairedConsistencyTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

print("\nStarting paired consistency QLoRA fine-tuning...\n")

trainer.train()

# ============================================================
# SAVE LoRA ADAPTER
# ============================================================

print("\nSaving QLoRA adapter...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 70)
print("PHI-3 QLoRA FINE-TUNING COMPLETE")
print("=" * 70)
print(f"Adapter saved to: {OUTPUT_DIR}")