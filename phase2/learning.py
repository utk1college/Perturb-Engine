"""GPU loading, answer-only training, scoring, and resumable evaluation."""
import gc
import math
import time
from contextlib import nullcontext
from pathlib import Path

from .common import (LETTERS, PARSER_VERSION, PROMPT_VERSION, adapter_hash, code_hash,
                     digest, environment, frozen_data, git_sha, parse_answer,
                     prompt_ids, read, stamp, write)


def cuda_setup():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required; CPU model offload is disabled.')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select ONE GPU per experiment with CUDA_VISIBLE_DEVICES. Parallel independent runs require distinct output directories.')
    torch.backends.cuda.matmul.allow_tf32 = True
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load(work, model_key, training=False, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    lock = read(Path(work) / 'lock.json')
    spec = lock['models'][model_key]
    dtype = cuda_setup()
    tokenizer = AutoTokenizer.from_pretrained(spec['repo'], revision=spec['revision'], trust_remote_code=False)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError('Model requires a chat template and EOS token')
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right' if training else 'left'
    model = AutoModelForCausalLM.from_pretrained(
        spec['repo'], revision=spec['revision'], trust_remote_code=False,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
        torch_dtype=dtype, device_map={'': 0}, attn_implementation='sdpa')
    # Match non-quantized layer precision for base, trained and reloaded inference.
    # PEFT's preparation promotes non-quantized BF16/FP16 parameters to FP32.
    from peft import prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training,
                                            gradient_checkpointing_kwargs={'use_reentrant': False})
    if training:
        from peft import LoraConfig, get_peft_model
        cfg = lock['config']
        model = get_peft_model(model, LoraConfig(r=cfg['rank'], lora_alpha=cfg['alpha'],
                 lora_dropout=cfg['dropout'], bias='none', task_type='CAUSAL_LM',
                 target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
        model.config.use_cache = False
    elif adapter is not None:
        from peft import PeftModel
        adapter_hash(adapter)
        config = read(Path(adapter) / 'adapter_config.json')
        if config['base_model_name_or_path'] != spec['repo']:
            raise ValueError('Adapter/base model mismatch')
        model = PeftModel.from_pretrained(model, str(adapter))
    model.train(training)
    # Trainer/Accelerate autocasts its forward. Fresh inference models do not.
    # Carry an explicit policy so scores/generation never depend on that wrapper.
    model._phase2_compute_dtype = dtype
    return model, tokenizer


def inference_precision(model):
    import torch
    dtype = getattr(model, '_phase2_compute_dtype', None)
    if dtype is None:
        return nullcontext()  # CPU test fixtures that are not quantized models.
    device = next(model.parameters()).device
    return torch.autocast(device_type=device.type, dtype=dtype)


def encode_example(tokenizer, r, axis, cap):
    ids = list(prompt_ids(tokenizer, r, axis))
    answer = tokenizer.encode(r['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
    if not ids or not answer:
        raise ValueError('Empty prompt/answer tokens')
    if len(ids) + len(answer) > cap:
        raise ValueError(f'Question {r["id"]} exceeds sequence cap; no truncation allowed')
    return {'input_ids': ids + answer, 'attention_mask': [1] * (len(ids) + len(answer)),
            'labels': [-100] * len(ids) + answer}


class AnswerCollator:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, rows):
        import torch
        width = math.ceil(max(len(r['input_ids']) for r in rows) / 8) * 8
        return {key: torch.tensor([r[key] + [value] * (width - len(r[key])) for r in rows], dtype=torch.long)
                for key, value in [('input_ids', self.pad), ('attention_mask', 0), ('labels', -100)]}


def training_rows(tokenizer, records, arm, cap):
    if arm not in ('clean', 'augmented'):
        raise ValueError('Unknown training arm')
    rows, excluded = [], []
    # Check BOTH views for BOTH arms, ensuring the same source cohort.
    for r in records:
        try:
            original = encode_example(tokenizer, r, 'original', cap)
            syntactic = encode_example(tokenizer, r, 'syntactic', cap)
        except ValueError:
            excluded.append(r['id'])
            continue
        rows.extend([original, syntactic if arm == 'augmented' else original.copy()])
    if not rows:
        raise ValueError('No trainable question pairs')
    return rows, excluded


def probe_batch(model, rows, collator, effective):
    """Measure forward/backward fit on longest samples without optimizer steps."""
    import torch
    worst = sorted(rows, key=lambda r: len(r['input_ids']), reverse=True)
    best, trials = 0, []
    for batch_size in [n for n in (1, 2, 4, 8, 16) if n <= effective and effective % n == 0]:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        batch = collator([worst[i % len(worst)] for i in range(batch_size)])
        batch = {k: v.cuda() for k, v in batch.items()}
        output = None
        try:
            output = model(**batch)
            if not torch.isfinite(output.loss):
                raise RuntimeError('Nonfinite loss during GPU probe')
            output.loss.backward()
            torch.cuda.synchronize()
            free, _ = torch.cuda.mem_get_info()
            safe = free >= 2 * 1024**3  # Reserve paged optimizer/runtime headroom.
            trials.append({'batch': batch_size, 'seconds': time.perf_counter() - start,
                           'peak_bytes': torch.cuda.max_memory_allocated(), 'safe_headroom': safe,
                           'tokens_per_second': batch['attention_mask'].sum().item() / (time.perf_counter() - start)})
            if safe:
                best = batch_size
            else:
                break
        except torch.cuda.OutOfMemoryError:
            trials.append({'batch': batch_size, 'oom': True})
            break
        finally:
            del output, batch
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
    if not best:
        raise RuntimeError('Even batch 1 lacks safe memory headroom. Inspect GPU occupancy/sequence lengths.')
    return best, trials


def score_continuations(model, sequences, starts, pad):
    """Exact summed conditional log probabilities, ignoring prompt and padding."""
    import torch
    width = max(map(len, sequences))
    device = next(model.parameters()).device
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in sequences], device=device)
    attention = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device=device)
    with torch.inference_mode(), inference_precision(model):
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
        scores = []
        for i, (seq, start) in enumerate(zip(sequences, starts)):
            if start < 1 or start >= len(seq):
                raise ValueError('Invalid continuation boundary')
            tail = logits[i, start - 1:len(seq) - 1].float().log_softmax(-1)
            target = ids[i, start:len(seq)]
            value = tail.gather(1, target[:, None]).sum()
            if not torch.isfinite(value):
                raise RuntimeError('Nonfinite candidate probability')
            scores.append(value.item())
    return scores


def predict_batch(model, tokenizer, requests):
    sequences, starts = [], []
    for r, axis in requests:
        prefix = list(prompt_ids(tokenizer, r, axis))
        for letter in LETTERS:
            suffix = tokenizer.encode(letter, add_special_tokens=False)
            if not suffix:
                raise ValueError('Empty label continuation')
            sequences.append(prefix + suffix)
            starts.append(len(prefix))
    if max(map(len, sequences)) > model.config.max_position_embeddings:
        raise ValueError('Evaluation prompt exceeds model context')
    scores = score_continuations(model, sequences, starts, tokenizer.pad_token_id)
    return [{'answer': LETTERS[max(range(4), key=lambda i: scores[4 * j + i])],
             'log_probabilities': dict(zip(LETTERS, scores[4 * j:4 * j + 4]))} for j in range(len(requests))]


def parity_report(before, after, tolerance=0.02):
    """Keep the original tolerance; expose numerical failures instead of hiding them."""
    if len(before) != len(after) or not before:
        raise ValueError('Reload parity needs matching nonempty predictions')
    differences = [[abs(a['log_probabilities'][k] - b['log_probabilities'][k]) for k in LETTERS]
                   for a, b in zip(before, after)]
    finite = all(math.isfinite(d) for row in differences for d in row)
    deltas = [max(row) for row in differences]
    def safe_predictions(rows):
        return [{**r, 'log_probabilities': {k: v if math.isfinite(v) else None
                                          for k, v in r['log_probabilities'].items()}}
                for r in rows]
    return {'passed': finite and all(a['answer'] == b['answer'] and math.isfinite(d) and d <= tolerance
                          for a, b, d in zip(before, after, deltas)),
            'method': 'independent fresh pinned base + saved adapter; matched explicit autocast',
            'tolerance': tolerance, 'finite_scores': finite,
            'max_log_probability_delta': max(deltas) if finite else None,
            'answer_mismatches': sum(a['answer'] != b['answer'] for a, b in zip(before, after)),
            'before': safe_predictions(before), 'after': safe_predictions(after)}


def evaluate(work, model_key, records, output, adapter=None, generation=False, batch_size=4, model=None, tokenizer=None):
    import torch
    work, output = Path(work), Path(output)
    lock = read(work / 'lock.json')
    manifest = {'model': model_key, 'model_revision': lock['models'][model_key],
                'data_hash': digest(records), 'adapter_hash': adapter_hash(adapter) if adapter else None,
                'prompt': PROMPT_VERSION, 'parser': PARSER_VERSION, 'quantization': 'nf4-double',
                'non_quantized_precision': 'fp32',
                'forward_precision': 'explicit-bf16-or-fp16-autocast',
                'generation': generation, 'generation_tokens': lock['config']['generation_tokens'],
                'generation_sample': lock['config']['generation_sample'],
                'code_hash': code_hash()}
    state = read(output) if output.exists() else {'manifest': manifest, 'created': stamp(), 'results': [], 'complete': False}
    if state['manifest'] != manifest:
        raise ValueError(f'Resume manifest mismatch: {output}')
    if state['complete']:
        return state['results']
    own = model is None
    if own:
        model, tokenizer = load(work, model_key, adapter=adapter)
    model.eval()
    done = {(r['id'], r['axis']) for r in state['results']}
    generated_ids = {r['id'] for r in sorted(records, key=lambda r: digest(r['id']))[:lock['config']['generation_sample']]}
    requests = [(r, a) for r in records for a in ['original'] + sorted(r['variants']) if (r['id'], a) not in done]
    cursor, size = 0, batch_size
    while cursor < len(requests):
        chunk = requests[cursor:cursor + size]
        try:
            predictions = predict_batch(model, tokenizer, chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if size == 1:
                raise
            size = max(1, size // 2)
            continue
        for (r, axis), prediction in zip(chunk, predictions):
            result = {'id': r['id'], 'axis': axis, 'subject': r['subject'], 'gold': r['answer'],
                      'family': r['variants'][axis]['family'] if axis != 'original' else 'original',
                      **prediction, 'correct': prediction['answer'] == r['answer']}
            if generation and r['id'] in generated_ids:
                ids = torch.tensor([prompt_ids(tokenizer, r, axis)], device=next(model.parameters()).device)
                with torch.inference_mode(), inference_precision(model):
                    generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                        max_new_tokens=lock['config']['generation_tokens'], pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id)
                raw = tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)
                result['raw_response'] = raw
                result['generated_answer'] = parse_answer(raw)
                result['generated_correct'] = result['generated_answer'] == r['answer']
            state['results'].append(result)
        cursor += len(chunk)
        write(output, state)
        if cursor % 100 < size:
            print(output.name, cursor, '/', len(requests), flush=True)
    state['complete'] = True
    state['finished'] = stamp()
    write(output, state)
    if own:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    return state['results']


def train(work, model_key, arm, seed, lr, epochs, run_id, max_steps=-1):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    work = Path(work)
    splits, seal = frozen_data(work)
    lock = read(work / 'lock.json')
    cfg = lock['config']
    folder = work / 'runs' / run_id
    path = folder / 'manifest.json'
    identity = {'model': model_key, 'arm': arm, 'seed': seed, 'lr': lr, 'epochs': epochs,
                'max_steps': max_steps, 'data_hash': seal['data_hash'], 'config_hash': lock['config_hash'],
                'code_hash': code_hash(), 'model_revision': lock['models'][model_key]}
    old = read(path) if path.exists() else None
    if old and old['identity'] != identity:
        raise ValueError('Training resume identity mismatch')
    if old and old['status'] == 'complete':
        adapter_hash(folder / 'adapter')
        return folder
    set_seed(seed)
    model, tokenizer = load(work, model_key, training=True)
    rows, excluded = training_rows(tokenizer, splits['train'], arm, cfg['max_sequence_cap'])
    if len(rows) // 2 < cfg['minimum_sizes']['train']:
        raise ValueError('Too few training groups survive the sequence cap')
    # Round observed maximum up to a GPU-friendly multiple without truncating.
    observed_cap = math.ceil(max(len(r['input_ids']) for r in rows) / 8) * 8
    collator = AnswerCollator(tokenizer.pad_token_id)
    micro, trials = probe_batch(model, rows, collator, cfg['effective_batch'])
    set_seed(seed)  # Probe consumes dropout RNG; restore prescribed seed.
    manifest = {'identity': identity, 'status': 'running', 'started': stamp(), 'git_sha': git_sha(),
                'environment': environment(), 'excluded_groups': excluded, 'examples': len(rows),
                'tokens_per_epoch': sum(len(r['input_ids']) for r in rows), 'max_length': observed_cap,
                'micro_batch': micro, 'batch_probe': trials}
    write(path, manifest)
    class FiniteLoss(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            for key in ('loss', 'grad_norm'):
                if logs and key in logs and not math.isfinite(float(logs[key])):
                    raise RuntimeError(f'Nonfinite {key}')
    args = TrainingArguments(output_dir=str(folder / 'checkpoints'), num_train_epochs=epochs,
        max_steps=max_steps, per_device_train_batch_size=micro,
        gradient_accumulation_steps=cfg['effective_batch'] // micro,
        learning_rate=lr, warmup_ratio=0.05, weight_decay=0.01,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        optim='paged_adamw_8bit', save_strategy='epoch', logging_steps=1,
        logging_nan_inf_filter=False, report_to='none', seed=seed, data_seed=seed,
        dataloader_num_workers=0, dataloader_pin_memory=True, remove_unused_columns=False,
        group_by_length=True, save_safetensors=True)
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
                      data_collator=collator, callbacks=[FiniteLoss()])
    checkpoints = sorted((folder / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
    if old and checkpoints:
        # Use the same effective microbatch when restoring optimizer/RNG state.
        previous_micro = old['micro_batch']
        if previous_micro != micro:
            raise ValueError('GPU probe selected a different batch size from the saved run; restore available GPU memory before resuming.')
    start = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
        trainer.save_model(str(folder / 'adapter'))
        tokenizer.save_pretrained(str(folder / 'adapter'))
        trainer.save_state()
        model.eval()
        sample = splits['dev'][:2]
        requests = [(r, axis) for r in sample for axis in ('original', 'syntactic')]
        before = predict_batch(model, tokenizer, requests)
        log_history = trainer.state.log_history
        # Dispose of the entire trainer/model before loading a pristine base.
        # unload()/rewrap retains PEFT metadata and is not a deployment reload test.
        del trainer, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        reloaded, tokenizer = load(work, model_key, adapter=folder / 'adapter')
        after = predict_batch(reloaded, tokenizer, requests)
        parity = parity_report(before, after)
        parity['requests'] = [{'id': r['id'], 'axis': axis} for r, axis in requests]
        write(folder / 'reload_parity.json', parity)
        if not parity['passed']:
            raise RuntimeError('Adapter save/reload parity failed; see reload_parity.json for scores/deltas')
        manifest.update(status='complete', finished=stamp(), training_seconds=time.perf_counter() - start,
                        adapter_hash=adapter_hash(folder / 'adapter'), reload_parity=True,
                        reload_parity_details=parity, log_history=log_history)
        write(path, manifest)
    except Exception:
        manifest.update(status='failed', failed_at=stamp())
        write(path, manifest)
        raise
    finally:
        if 'trainer' in locals():
            del trainer
        if 'model' in locals():
            del model
        if 'tokenizer' in locals():
            del tokenizer
        if 'reloaded' in locals():
            del reloaded
        gc.collect()
        torch.cuda.empty_cache()
    return folder
