"""Same prompts, eligibility, precision and training schedule for both arms.

All commands use reviewed sealed data. No dataset rewriting occurs here.
"""
import argparse
import math
import importlib.metadata
from pathlib import Path

from .common import code_hash, digest, file_hash, read_json, read_rows, write_json, write_rows
from .prepare import frozen


def environment():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "transformers", "peft", "accelerate", "bitsandbytes")}


def prompt(row, question):
    context = f"Passage:\n{row['context']}\n\n" if row.get("context") else ""
    labels = "ABCDE"[:len(row["choices"])]
    if len(row["choices"]) not in {4, 5}:
        raise ValueError("Only four/five-option tasks are supported")
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(labels, row["choices"]))
    return [{"role": "user", "content": f"{context}{question}\n\n{options}\n\nAnswer with one letter: {', '.join(labels)}."}]


def encode(tokenizer, row, question):
    from collections.abc import Mapping
    result=tokenizer.apply_chat_template(prompt(row, question), tokenize=True, add_generation_prompt=True)
    # Tokenizer versions differ in their default list versus BatchEncoding
    # return. Count and score actual tokens, never dictionary keys.
    if isinstance(result,Mapping):result=result['input_ids']
    if not isinstance(result,list) or not result or any(not isinstance(t,int) for t in result):
        raise ValueError('Expected a flat, nonempty token ID list')
    return result


def label_ids(tokenizer, count=5):
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in "ABCDE"[:count]]
    if count not in {4, 5} or any(len(v) != 1 for v in ids) or len({v[0] for v in ids}) != count:
        raise ValueError("Scorer requires distinct single-token answer letters")
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define EOS")
    return [v[0] for v in ids]


def encode_training(examples, labels, eos):
    result = []
    for row in examples:
        answer = [labels["ABCDE".index(row["answer"])] , eos]
        inputs = row["input_ids"]
        result.append({"input_ids": inputs + answer, "labels": [-100] * len(inputs) + answer})
    return result


def initialize(data, output, model, revision, cap=2048):
    from transformers import AutoTokenizer
    seal = frozen(data)
    if Path(output).exists():
        raise FileExistsError(output)
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Use an explicit model commit SHA")
    versions = environment()
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    letters = label_ids(tokenizer)
    Path(output).mkdir(parents=True)
    rows, excluded = [], []
    for role in ("train", "validation", "test"):
        for row in read_rows(Path(data) / f"{role}.jsonl"):
            texts = {"original": row["question"], **row["variants"]}
            ids = {view: encode(tokenizer, row, text) for view, text in texts.items()}
            if any(len(v) + 2 > cap for v in ids.values()):
                excluded.append({"id": row["id"], "role": role, "reason": "exceeds_common_token_budget",
                                 "lengths": {k: len(v) for k, v in ids.items()}})
            else:
                rows.append({**row, "inputs": ids, "input_hashes": {k: digest(v) for k, v in ids.items()}})
    for role in ("train", "validation", "test"):
        if not any(r["role"] == role for r in rows):
            raise ValueError(f"No eligible {role} questions")
        write_rows(Path(output) / f"{role}.jsonl", (r for r in rows if r["role"] == role))
    write_rows(Path(output) / "excluded.jsonl", excluded)
    protocol = {"model": model, "revision": revision, "data_seal_sha256": file_hash(Path(data) / "seal.json"),
                "schema_version": 2,
                "code_hash": code_hash(), "cap": cap, "label_ids": letters, "eos_id": tokenizer.eos_token_id,
                "environment": versions,
                "chat_template_sha256": digest(tokenizer.chat_template),
                "training": {"epochs": 2, "learning_rate": 2e-5, "rank": 16, "alpha": 32, "dropout": 0.05,
                    "micro_batch": 1, "gradient_accumulation": 16, "warmup_ratio": 0.05,
                    "weight_decay": 0.01, "max_grad_norm": 1.0, "lr_scheduler": "linear"},
                "final_seeds": [42, 123, 2026],
                "scorer": "conditional single-token scores over the actual four/five options; ties choose first letter",
                "precision": "4-bit NF4, double quantization, float16 compute; base and adapters identical loading",
                "selection": "Fixed initial settings; no parameter sweep. Final epochs fixed before test access.",
                "files": {p.name: file_hash(p) for p in sorted(Path(output).glob("*.jsonl"))}}
    write_json(Path(output) / "protocol.json", protocol)


def guard(work):
    protocol = read_json(Path(work) / "protocol.json")
    if protocol["code_hash"] != code_hash():
        raise ValueError("Experiment source changed; preserve this run and create a new experiment")
    for name, expected in protocol["files"].items():
        if file_hash(Path(work) / name) != expected:
            raise ValueError(f"Experiment data changed: {name}")
    return protocol


def training_views(rows, arm):
    if arm not in {"original", "augmented"}:
        raise ValueError("Unknown arm")
    examples = []
    for row in rows:
        if set(row["inputs"]) != {"original", "lexical", "syntactic"}:
            raise ValueError("Primary training requires exactly three versions per question")
        for view in ("original", "lexical", "syntactic"):
            used = "original" if arm == "original" else view
            examples.append({"id": row["id"], "view": used, "input_ids": row["inputs"][used], "answer": row["answer"]})
    return examples


def load_model(protocol):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA experiment requires a CUDA GPU")
    if environment() != protocol["environment"]:
        raise ValueError("Experiment dependency versions changed")
    tokenizer = AutoTokenizer.from_pretrained(protocol["model"], revision=protocol["revision"])
    if label_ids(tokenizer, len(protocol["label_ids"])) != protocol["label_ids"] or digest(tokenizer.chat_template) != protocol["chat_template_sha256"]:
        raise ValueError("Tokenizer changed")
    model = AutoModelForCausalLM.from_pretrained(protocol["model"], revision=protocol["revision"],
        device_map={"": 0}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    return model, tokenizer


def probabilities(model, inputs, labels):
    import torch
    x = torch.tensor([inputs], device=model.get_input_embeddings().weight.device)
    with torch.inference_mode():
        logp = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, -1].float().log_softmax(-1)
    return [float(logp[i]) for i in labels]


def train(work, arm, seed):
    import torch
    import transformers
    import peft
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, set_seed
    protocol = guard(work)
    if seed not in protocol["final_seeds"]:
        raise ValueError("Seed not in the frozen protocol")
    output = Path(work) / f"{arm}-seed{seed}"
    if output.exists():
        raise FileExistsError("Run already exists; retain incomplete runs")
    set_seed(seed)
    model, tokenizer = load_model(protocol)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    settings = protocol["training"]
    model = get_peft_model(model, LoraConfig(r=settings["rank"], lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"], bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.enable_input_require_grads()
    source = read_rows(Path(work) / "train.jsonl")
    examples = training_views(source, arm)
    labels = protocol["label_ids"]
    encoded = encode_training(examples, labels, protocol["eos_id"])

    class Dataset:
        def __len__(self):
            return len(encoded)
        def __getitem__(self, index):
            return encoded[index]

    def collate(batch):
        longest = max(len(r["input_ids"]) for r in batch)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        return {"input_ids": torch.tensor([r["input_ids"] + [pad] * (longest - len(r["input_ids"])) for r in batch]),
                "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (longest - len(r["input_ids"])) for r in batch]),
                "labels": torch.tensor([r["labels"] + [-100] * (longest - len(r["labels"])) for r in batch])}

    output.mkdir(parents=True)
    manifest = {"status": "running", "arm": arm, "seed": seed,
                "protocol_sha256": file_hash(Path(work) / "protocol.json"),
                "groups": len(source), "presentations_per_epoch": len(examples),
                "input_tokens_per_epoch": sum(len(r["input_ids"]) for r in examples),
                "training_order_sha256": digest([r["id"] for r in examples]),
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}}
    write_json(output / "run.json", manifest)
    args = TrainingArguments(output_dir=str(output), num_train_epochs=settings["epochs"],
        learning_rate=settings["learning_rate"], per_device_train_batch_size=settings["micro_batch"],
        gradient_accumulation_steps=settings["gradient_accumulation"], seed=seed, data_seed=seed,
        warmup_ratio=settings["warmup_ratio"], weight_decay=settings["weight_decay"],
        max_grad_norm=settings["max_grad_norm"], lr_scheduler_type=settings["lr_scheduler"],
        optim="paged_adamw_8bit", fp16=True, gradient_checkpointing=True,
        save_strategy="no", logging_steps=10, report_to="none", remove_unused_columns=False,
        dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=Dataset(), data_collator=collate)
    try:
        result = trainer.train()
        if not math.isfinite(result.training_loss):
            raise ValueError("Nonfinite training loss")
        adapter = output / "adapter"
        trainer.save_model(str(adapter))
        tokenizer.save_pretrained(str(adapter))
        model.eval()
        probes = [r["inputs"]["original"] for r in source[:3]]
        scores = [probabilities(model, p, labels) for p in probes]
        write_json(output / "reload_probe.json", {"inputs": probes, "scores": scores})
        manifest.update(status="trained_pending_reload", loss=result.training_loss,
                        history=trainer.state.log_history,
                        adapter_files={p.name: file_hash(p) for p in adapter.iterdir() if p.is_file()})
        write_json(output / "run.json", manifest)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(output / "run.json", manifest)
        raise


def checked_adapter(work, adapter, model):
    from peft import PeftModel
    protocol = guard(work)
    run = read_json(Path(adapter).parent / "run.json")
    if run["status"] not in {"trained_pending_reload", "complete"} or run["protocol_sha256"] != file_hash(Path(work) / "protocol.json"):
        raise ValueError("Incomplete or mismatched run")
    for name, expected in run["adapter_files"].items():
        if file_hash(Path(adapter) / name) != expected:
            raise ValueError("Adapter changed")
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    probe = read_json(Path(adapter).parent / "reload_probe.json")
    scores = [probabilities(model, p, protocol["label_ids"]) for p in probe["inputs"]]
    # Quantized reloads may have small numeric differences: record full scores;
    # require EXACT predicted-letter parity, without an invented score tolerance.
    if [max(range(len(s)), key=lambda i: s[i]) for s in scores] != [max(range(len(s)), key=lambda i: s[i]) for s in probe["scores"]]:
        raise ValueError("Adapter reload changed probe predictions")
    if run["status"] != "complete":
        run.update(status="complete", reload_scores=scores, reload_prediction_parity=True)
        write_json(Path(adapter).parent / "run.json", run)
    return model


def evaluate(work, role, output, adapter=None):
    from .metrics import score, breakdown
    protocol = guard(work)
    if Path(output).exists():
        raise FileExistsError(output)
    if role == "test" and not (Path(work) / "final_plan.json").exists():
        raise ValueError("Freeze the final comparison plan before test evaluation")
    if role == "test":
        final = read_json(Path(work) / "final_plan.json")
        if final["protocol_sha256"] != file_hash(Path(work) / "protocol.json"):
            raise ValueError("Final plan does not match protocol")
        for name, expected in final["runs"].items():
            if file_hash(Path(work) / name) != expected:
                raise ValueError("A final training run changed after freezing")
        if adapter:
            run_path = str((Path(adapter).parent / "run.json").relative_to(work))
            if run_path not in final["runs"]:
                raise ValueError("Adapter is not in the frozen final comparison")
    model, tokenizer = load_model(protocol)
    if adapter:
        model = checked_adapter(work, adapter, model)
    model.eval()
    predictions = []
    for row in read_rows(Path(work) / f"{role}.jsonl"):
        for view in ("original", "lexical", "syntactic"):
            values = probabilities(model, row["inputs"][view], protocol["label_ids"][:len(row["choices"])])
            predictions.append({"id": row["id"], "view": view, "answer": row["answer"],
                                "prediction": "ABCDE"[max(range(len(values)), key=lambda i: values[i])],
                                "option_count": len(row["choices"]), "subject": row["subject"],
                                "letter_log_probabilities": values, "input_hash": row["input_hashes"][view],
                                "rule": row.get("selected_rules", {}).get(view, "original"),
                                "source": row["source"]["repo"]})
    if not predictions:
        raise ValueError("No evaluation questions")
    write_rows(output, predictions)
    write_json(str(output) + ".metrics.json", {"metrics": score(predictions),
        "breakdown": breakdown(predictions),
        "by_source": {repo: score([r for r in predictions if r["source"] == repo]) for repo in sorted({r["source"] for r in predictions})},
        "torch_version": __import__('torch').__version__,
        "protocol_sha256": file_hash(Path(work) / "protocol.json"), "adapter": str(adapter) if adapter else None,
        "predictions_sha256": file_hash(output)})


def freeze_final(work):
    protocol = guard(work)
    target = Path(work) / "final_plan.json"
    if target.exists():
        raise FileExistsError(target)
    required = {}
    # A one-seed smoke trial cannot quietly become the final comparison.
    for arm in ("original", "augmented"):
        for seed in protocol["final_seeds"]:
            run = Path(work) / f"{arm}-seed{seed}" / "run.json"
            record = read_json(run)
            if record.get("arm") != arm or record.get("seed") != seed:
                raise ValueError("Final run identity differs from its arm/seed path")
            if record["status"] != "complete" or record["protocol_sha256"] != file_hash(Path(work) / "protocol.json"):
                raise ValueError("Finish training and reload checks for both arms and all seeds first")
            required[str(run.relative_to(work))] = file_hash(run)
    write_json(target, {"protocol_sha256": file_hash(Path(work) / "protocol.json"), "runs": required,
                       "note": "Both fixed two-epoch arms, seeds 42/123/2026; no test-driven selection."})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["initialize", "train", "evaluate", "freeze-final"])
    p.add_argument("--work", required=True)
    p.add_argument("--data")
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--cap", type=int, default=2048)
    p.add_argument("--arm", choices=["original", "augmented"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--role", choices=["validation", "test"], default="validation")
    p.add_argument("--output")
    p.add_argument("--adapter")
    args = p.parse_args()
    if args.action == "initialize":
        if not all((args.data, args.model, args.revision)):
            p.error("initialize requires --data, --model and --revision")
        initialize(args.data, args.work, args.model, args.revision, args.cap)
    elif args.action == "train":
        if not args.arm:
            p.error("train requires --arm")
        train(args.work, args.arm, args.seed)
    elif args.action == "freeze-final":
        freeze_final(args.work)
    else:
        if not args.output:
            p.error("evaluate requires --output")
        evaluate(args.work, args.role, args.output, args.adapter)
