"""Pairs stay together through batching, loss calculation and checkpoint reload."""
import gc
import math
import time
from pathlib import Path

from phase2.common import adapter_hash, digest, environment, git_sha, prompt_ids, read, stamp, write
from phase2.learning import (AnswerCollator, encode_example, inference_precision, load,
                             parity_report, predict_batch)
from .common import ARMS, SYNTAX_AXES, code_hash, evaluation_axes, frozen, guard_source


def candidate_ids(tokenizer):
    values = [tokenizer.encode(c, add_special_tokens=False) for c in 'ABCD']
    if any(len(v) != 1 for v in values) or len({v[0] for v in values}) != 4:
        raise ValueError('Paired four-choice loss requires four distinct single-token labels for this tokenizer')
    return [v[0] for v in values]


def reload_sample(model, tokenizer, requests):
    # Same small batches before/after reload, even with the longest allowed stems.
    return [p for i in range(0, len(requests), 2) for p in predict_batch(model, tokenizer, requests[i:i + 2])]


class PairDataset:
    def __init__(self, tokenizer, records, arm, cap):
        if arm not in ARMS:
            raise ValueError('Unknown arm')
        self.rows, self.excluded, self.epoch = [], [], 0
        for r in records:
            try:
                views = [encode_example(tokenizer, r, a, cap) for a in ('original',) + SYNTAX_AXES]
            except ValueError:
                self.excluded.append(r['id'])
                continue
            self.rows.append({'id': r['id'], 'views': views, 'arm': arm,
                              'length': max(len(v['input_ids']) for v in views)})
        if not self.rows:
            raise ValueError('No trainable pairs')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        # Each epoch sees one rewrite; across two epochs both are exposed.
        variant = 1 + ((self.epoch + i) % 2)
        views = [r['views'][0], r['views'][0] if r['arm'] == 'clean' else r['views'][variant]]
        return {'views': views, 'length': r['length']}


class PairCollator:
    def __init__(self, pad):
        self.collator = AnswerCollator(pad)

    def __call__(self, rows):
        import torch
        views = [v for r in rows for v in r['views']]
        output = self.collator(views)
        output['answer_starts'] = torch.tensor([next(i for i, x in enumerate(v['labels']) if x != -100) for v in views])
        return output


def pair_objective(output, starts, labels, weight):
    """Full-vocabulary answer CE plus symmetric JS over four choice scores."""
    import torch
    if output.logits.shape[0] % 2 or len(starts) != output.logits.shape[0] or bool((starts < 1).any()):
        raise ValueError('Loss requires adjacent original/rewrite pairs and valid boundaries')
    logits = output.logits[torch.arange(len(starts), device=starts.device), starts - 1].float()
    log_p = logits[:, labels].log_softmax(-1)
    p = log_p.exp().reshape(-1, 2, 4)
    log_p = log_p.reshape(-1, 2, 4)
    mixture = (p[:, 0] + p[:, 1]) / 2
    log_mixture = mixture.clamp_min(torch.finfo(torch.float32).tiny).log()
    js = .5 * ((p[:, 0] * (log_p[:, 0] - log_mixture)).sum(-1) +
               (p[:, 1] * (log_p[:, 1] - log_mixture)).sum(-1)).mean()
    loss = output.loss + weight * js
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('Nonfinite CE/JS loss')
    return loss, output.loss, js


def trainer_types(dataset, labels, weight, seed):
    """Reusable trainer seam: exercised with real CPU Trainer and GPU LoRA alike."""
    import torch
    from transformers import Trainer, TrainerCallback

    class Buckets(torch.utils.data.Sampler):
        def __iter__(self):
            import random
            rng = random.Random(seed + dataset.epoch)
            ordered = sorted(range(len(dataset)), key=lambda i: dataset.rows[i]['length'])
            blocks = [ordered[i:i + 64] for i in range(0, len(ordered), 64)]
            rng.shuffle(blocks)
            for block in blocks:
                rng.shuffle(block)
                yield from block
        def __len__(self):
            return len(dataset)

    class Epoch(TrainerCallback):
        def on_epoch_begin(self, args, state, control, **kwargs):
            dataset.epoch = int(state.epoch or 0)
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and any(not math.isfinite(float(logs[k])) for k in ('loss', 'grad_norm') if k in logs):
                raise RuntimeError('Nonfinite training diagnostic')

    class PairTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return Buckets()
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            starts = inputs['answer_starts']
            output = model(**{k: v for k, v in inputs.items() if k != 'answer_starts'})
            total, ce, js = pair_objective(output, starts, labels.to(starts.device), weight)
            self.last_components = {'answer_ce': ce.detach().item(), 'pair_js': js.detach().item()}
            return (total, output) if return_outputs else total
        def log(self, logs, start_time=None):
            logs.update(getattr(self, 'last_components', {}))
            return super().log(logs, start_time)

    return PairTrainer, Epoch


def evaluate(work, model_key, records, path, adapter=None):
    import torch
    work, path = Path(work), Path(path)
    lock = guard_source(work)
    identity = {'model': lock['models'][model_key], 'data_hash': digest(records), 'code_hash': code_hash(),
                'adapter_hash': adapter_hash(adapter) if adapter else None,
                'scorer': 'chat-mcq-v1/conditional-ABCD/NF4/explicit-autocast'}
    state = read(path) if path.exists() else {'identity': identity, 'created': stamp(), 'results': [], 'complete': False}
    if state['identity'] != identity:
        raise ValueError(f'Evaluation resume identity differs: {path}')
    expected = {(r['id'], a) for r in records for a in evaluation_axes(r)}
    done = {(r['id'], r['axis']) for r in state['results']}
    if len(done) != len(state['results']) or not done <= expected:
        raise ValueError('Unexpected/duplicate retained predictions')
    if state['complete']:
        if done != expected:
            raise ValueError('Complete evaluation has missing predictions')
        return state['results']
    model, tokenizer = load(work, model_key, adapter=adapter)
    try:
        requests = [(r, a) for r in records for a in evaluation_axes(r) if (r['id'], a) not in done]
        cursor, batch = 0, 4
        while cursor < len(requests):
            chunk = requests[cursor:cursor + batch]
            try:
                predictions = predict_batch(model, tokenizer, chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            for (r, axis), p in zip(chunk, predictions):
                state['results'].append({'id': r['id'], 'axis': axis, 'gold': r['answer'], **p,
                     'correct': p['answer'] == r['answer'], 'subject': r['subject'],
                     'family': 'original' if axis == 'original' else r['variants'][axis]['family']})
            cursor += len(chunk)
            write(path, state)
            if cursor % 100 < batch:
                print(path.name, cursor, '/', len(requests), flush=True)
        state.update(complete=True, finished=stamp())
        write(path, state)
        return state['results']
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def train(work, model_key, arm, seed, lr, weight, run_id, size=None, max_steps=-1, epochs=None):
    import torch
    from transformers import TrainingArguments, set_seed
    work = Path(work)
    cfg = guard_source(work)['config']
    epochs = cfg['epochs'] if epochs is None else epochs
    if epochs not in range(1, cfg['epochs'] + 1):
        raise ValueError('Epoch count must be within the pinned tuning budget')
    splits, seal = frozen(work)
    rows = splits['train'][:size] if size else splits['train']
    if arm != 'consistency' and weight != 0:
        raise ValueError('Only consistency arm may add JS')
    path = work / 'runs' / run_id
    identity = {'model': model_key, 'arm': arm, 'seed': seed, 'lr': lr, 'lambda': weight,
                'epochs': epochs, 'size': len(rows), 'max_steps': max_steps,
                'data_hash': seal['data_hash'], 'train_ids_hash': digest([r['id'] for r in rows]),
                'code_hash': code_hash()}
    old = read(path / 'manifest.json') if (path / 'manifest.json').exists() else None
    if old and old['identity'] != identity:
        raise ValueError('Training resume identity differs')
    if old and old['status'] == 'complete':
        if adapter_hash(path / 'adapter') != old['adapter_hash']:
            raise ValueError('Saved adapter changed')
        return path
    set_seed(seed)
    model, tokenizer = load(work, model_key, training=True)
    dataset = PairDataset(tokenizer, rows, arm, cfg['max_sequence_cap'])
    if dataset.excluded:
        raise ValueError('A reviewed group exceeds sequence cap. Do not change cohorts between arms; create a new data protocol.')
    collator, labels = PairCollator(tokenizer.pad_token_id), candidate_ids(tokenizer)
    label_tensor = torch.tensor(labels, device='cuda')

    def forward_loss(batch):
        starts = batch['answer_starts']
        output = model(**{k: v for k, v in batch.items() if k != 'answer_starts'})
        return pair_objective(output, starts, label_tensor, weight)

    # Probe the actual paired loss, autocast and an optimizer step, on longest pairs.
    micro, trials = 0, []
    worst = sorted(range(len(dataset)), key=lambda i: dataset.rows[i]['length'], reverse=True)
    initial_adapter = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    if not initial_adapter:
        raise RuntimeError('No trainable adapter parameters')
    try:
        for pairs in (1, 2, 4, 8):
            if cfg['effective_batch'] % (2 * pairs):
                continue
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            batch = {k: v.cuda() for k, v in collator([dataset[worst[i % len(worst)]] for i in range(pairs)]).items()}
            optimizer = None
            try:
                import bitsandbytes as bnb
                optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)
                with inference_precision(model):
                    loss, ce, js = forward_loss(batch)
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize()
                free, _ = torch.cuda.mem_get_info()
                safe = free >= 2 * 1024**3
                trials.append({'pairs': pairs, 'views': 2 * pairs, 'peak_bytes': torch.cuda.max_memory_allocated(),
                               'safe_headroom': safe, 'seconds': time.perf_counter() - start})
                if safe:
                    micro = pairs
                else:
                    break
            except torch.cuda.OutOfMemoryError:
                trials.append({'pairs': pairs, 'oom': True})
                break
            finally:
                model.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if name in initial_adapter:
                            p.copy_(initial_adapter[name])
                del optimizer, batch
                if 'loss' in locals():
                    del loss, ce, js
        if not micro:
            raise RuntimeError('No safe paired microbatch on the available GPU')
    finally:
        del initial_adapter
        gc.collect()
        torch.cuda.empty_cache()
    if old and old['micro_pairs'] != micro:
        raise ValueError('Available GPU memory changed the resume microbatch')
    set_seed(seed)
    manifest = {'identity': identity, 'status': 'running', 'started': stamp(), 'environment': environment(),
                'git_sha': git_sha(), 'micro_pairs': micro, 'batch_probe': trials,
                'tokens_per_epoch_upper_bound': sum(2 * r['length'] for r in dataset.rows)}
    write(path / 'manifest.json', manifest)

    PairTrainer, Epoch = trainer_types(dataset, label_tensor, weight, seed)
    args = TrainingArguments(output_dir=str(path / 'checkpoints'), num_train_epochs=epochs, max_steps=max_steps,
        per_device_train_batch_size=micro, gradient_accumulation_steps=cfg['effective_batch'] // (2 * micro),
        learning_rate=lr, warmup_ratio=.05, weight_decay=.01,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        optim='paged_adamw_8bit', save_strategy='epoch', logging_steps=5, logging_nan_inf_filter=False,
        report_to='none', seed=seed, data_seed=seed, dataloader_num_workers=0,
        remove_unused_columns=False, dataloader_pin_memory=True, save_safetensors=True)
    trainer = PairTrainer(model=model, args=args, train_dataset=dataset, data_collator=collator, callbacks=[Epoch()])
    # Our compute_loss handles its own average, irrespective of model kwargs introspection.
    trainer.model_accepts_loss_kwargs = False
    checkpoints = sorted((path / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
    diagnostic_batch = {k: v.cuda() for k, v in collator([dataset[i] for i in range(min(2, len(dataset)))]).items()}
    model.eval()
    with torch.no_grad(), inference_precision(model):
        initial_ce = forward_loss(diagnostic_batch)[1].item()
    model.train()
    start = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
        trainer.save_model(str(path / 'adapter'))
        tokenizer.save_pretrained(str(path / 'adapter'))
        trainer.save_state()
        model.eval()
        with torch.no_grad(), inference_precision(model):
            final_ce = forward_loss(diagnostic_batch)[1].item()
        requests = [(r, a) for r in splits['dev'][:2] for a in ('original',) + SYNTAX_AXES]
        before = reload_sample(model, tokenizer, requests)
        history = trainer.state.log_history
        manifest['diagnostic_ce'] = {'before': initial_ce, 'after': final_ce}
        if max_steps > 0 and initial_ce > .001 and final_ce >= initial_ce:
            raise RuntimeError('Tiny-batch GPU smoke loss did not decrease; inspect diagnostic CE')
        del trainer, model, tokenizer, diagnostic_batch
        gc.collect()
        torch.cuda.empty_cache()
        fresh, tokenizer = load(work, model_key, adapter=path / 'adapter')
        after = reload_sample(fresh, tokenizer, requests)
        parity = parity_report(before, after)
        write(path / 'reload_parity.json', parity)
        del fresh
        if not parity['passed']:
            raise RuntimeError('Saved adapter reload parity failed; see reload_parity.json')
        manifest.update(status='complete', finished=stamp(), seconds=time.perf_counter() - start,
                        adapter_hash=adapter_hash(path / 'adapter'), reload_parity=True, log_history=history)
        write(path / 'manifest.json', manifest)
        return path
    except Exception as error:
        manifest.update(status='failed', error=str(error), failed_at=stamp())
        write(path / 'manifest.json', manifest)
        raise
    finally:
        if 'trainer' in locals():
            del trainer
        if 'model' in locals():
            del model
        if 'tokenizer' in locals():
            del tokenizer
        gc.collect()
        torch.cuda.empty_cache()
