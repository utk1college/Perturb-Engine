"""Bounded development selection and sealed final experiment orchestration."""
import gc
from pathlib import Path

from .common import adapter_hash, code_hash, digest, frozen_data, read, stamp, write
from .learning import evaluate, load, train, predict_batch, parity_report
from .metrics import summarize


def pilot(work, model):
    splits, _ = frozen_data(work)
    folder = train(work, model, 'augmented', 42, 5e-5, 1, f'pilot-{model}', max_steps=10)
    evaluate(work, model, splits['dev'][:10], Path(work) / 'evaluations' / f'pilot-{model}.json',
             adapter=folder / 'adapter', generation=True, batch_size=1)


def recover_pilot(work, model):
    """Verify the saved 10-step pilot against its retained in-memory reference.

    Only a failed pilot may use this migration; scientific training runs cannot.
    Preserve both the original code identity and failed diagnostic as evidence.
    """
    import torch
    work = Path(work)
    splits, seal = frozen_data(work)
    lock = read(work / 'lock.json')
    folder = work / 'runs' / f'pilot-{model}'
    path = folder / 'manifest.json'
    manifest = read(path)
    identity = manifest['identity']
    expected = {'model': model, 'arm': 'augmented', 'seed': 42, 'lr': 5e-5,
                'epochs': 1, 'max_steps': 10, 'data_hash': seal['data_hash'],
                'config_hash': lock['config_hash'], 'model_revision': lock['models'][model]}
    if any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError('Only the matching 10-step pilot can be recovered')
    if (work / 'final_protocol.json').exists():
        raise ValueError('Final protocol sealed; pilot recovery is closed')
    proof = folder / 'reload_parity.autocast.json'
    if manifest['status'] == 'complete':
        if manifest.get('pilot_recovery', {}).get('verification_code_hash') != code_hash():
            raise ValueError('Completed pilot was not verified under this code')
        if not read(proof)['passed'] or adapter_hash(folder / 'adapter') != manifest['adapter_hash']:
            raise ValueError('Recovered pilot proof/adapter changed')
    else:
        if manifest['status'] != 'failed':
            raise ValueError('Pilot must be failed and stopped before recovery')
        previous = read(folder / 'reload_parity.json')
        if previous['method'] != 'independent fresh pinned base + saved adapter; same non-quantized precision':
            raise ValueError('Unexpected prior diagnostic; do not guess a recovery')
        if previous['passed'] or not previous['finite_scores'] or previous['answer_mismatches']:
            raise ValueError('This recovery only applies to the recorded precision mismatch')
        requests = [(r, axis) for r in splits['dev'][:2] for axis in ('original', 'syntactic')]
        request_ids = [{'id': r['id'], 'axis': a} for r, a in requests]
        if previous['requests'] != request_ids:
            raise ValueError('Diagnostic requests differ from frozen development data')
        saved_hash = adapter_hash(folder / 'adapter')
        loaded, tokenizer = load(work, model, adapter=folder / 'adapter')
        try:
            after = predict_batch(loaded, tokenizer, requests)
        finally:
            del loaded, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
        report = parity_report(previous['before'], after, tolerance=0.02)
        report['requests'] = request_ids
        report['reference'] = 'retained trained-model scores in original reload_parity.json'
        report['verification_code_hash'] = code_hash()
        report['adapter_hash'] = saved_hash
        write(proof, report)
        print('Reload parity:', report['passed'], 'max delta:', report['max_log_probability_delta'], flush=True)
        if not report['passed']:
            raise RuntimeError('Pilot recovery verification failed; see reload_parity.autocast.json. No training was repeated.')
        if saved_hash != adapter_hash(folder / 'adapter'):
            raise ValueError('Saved adapter changed during verification')
        manifest.update(status='complete', finished=stamp(), adapter_hash=saved_hash, reload_parity=True,
            reload_parity_details=report, pilot_recovery={'verification_code_hash': code_hash(),
                'original_training_code_hash': identity['code_hash'], 'verified_at': stamp(),
                'scope': 'hardware pilot only; no scientific result reuse'})
        write(path, manifest)
    evaluate(work, model, splits['dev'][:10], work / 'evaluations' / f'pilot-{model}.json',
             adapter=folder / 'adapter', generation=True, batch_size=1)
    print('Pilot recovered and development smoke evaluation complete. Ready for Tune.', flush=True)


def tune(work, model):
    import torch
    work = Path(work)
    if (work / 'final_protocol.json').exists():
        raise ValueError('Final protocol already sealed: tuning is closed')
    splits, seal = frozen_data(work)
    cfg = read(work / 'lock.json')['config']
    base = evaluate(work, model, splits['dev'], work / 'evaluations' / f'dev-{model}-base.json')
    floor = summarize(base)['axes']['original']['accuracy'] - cfg['clean_accuracy_margin']
    selections = {}
    for arm in ('clean', 'augmented'):
        candidates = []
        for lr in cfg['learning_rates']:
            run_id = f'tune-{model}-{arm}-{lr:g}'
            folder = train(work, model, arm, cfg['seeds'][0], lr, cfg['epochs'], run_id)
            manifest = read(folder / 'manifest.json')
            checkpoints = sorted((folder / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
            # Fresh base per checkpoint: never reuse an unload()/rewrap-mutated
            # PEFT object. Weights are cached, so this does not redownload them.
            for cp in checkpoints:
                name = run_id + '-' + cp.name
                rows = evaluate(work, model, splits['dev'], work / 'evaluations' / (name + '.json'),
                                adapter=cp)
                metrics = summarize(rows)
                epoch = read(cp / 'trainer_state.json')['epoch']
                # Final epoch can be fractional after interruption; finish before selection.
                candidate = {'lr': lr, 'epochs': round(epoch), 'checkpoint': str(cp),
                             'joint': metrics['axes']['syntactic']['joint_accuracy'],
                             'original': metrics['axes']['original']['accuracy'],
                             'manifest_hash': digest(manifest), 'checkpoint_hash': adapter_hash(cp)}
                if candidate['epochs'] >= 1:
                    candidates.append(candidate)
            gc.collect()
            torch.cuda.empty_cache()
        feasible = [r for r in candidates if r['original'] >= floor]
        if not feasible:
            write(work / 'selections' / f'{model}-{arm}-failed.json', candidates)
            raise ValueError(f'No {model}/{arm} checkpoint meets development clean-accuracy guardrail. Investigate development results before proceeding.')
        best = max(feasible, key=lambda r: (r['joint'], r['original'], -r['epochs'], -r['lr']))
        selections[arm] = {'selected': best, 'all_candidates': candidates}
    write(work / 'selections' / f'{model}.json', {'model': model, 'data_hash': seal['data_hash'],
          'code_hash': code_hash(), 'clean_floor': floor, 'arms': selections, 'selected_on': 'dev only'})


def seal_final(work):
    work = Path(work)
    splits, seal = frozen_data(work)
    lock = read(work / 'lock.json')
    cfg = lock['config']
    selections = {m: read(work / 'selections' / f'{m}.json') for m in cfg['models']}
    for value in selections.values():
        if value['data_hash'] != seal['data_hash'] or value['code_hash'] != code_hash():
            raise ValueError('Selection no longer matches data/code')
    protocol = {'models': list(cfg['models']), 'seeds': cfg['seeds'], 'selections': selections,
                'data_hash': seal['data_hash'], 'code_hash': code_hash(),
                'bootstrap_samples': cfg['bootstrap_samples'], 'clean_accuracy_margin': cfg['clean_accuracy_margin'],
                'endpoint': 'joint original+syntactic correctness', 'primary_comparators': ['base', 'clean'],
                'multiplicity': 'Holm across every model/seed/comparator joint endpoint comparison',
                'scorer': 'summed conditional log probability of A/B/C/D continuations'}
    path = work / 'final_protocol.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Existing final protocol cannot be overwritten')
    write(path, protocol)


def final(work, generation=False):
    work = Path(work)
    protocol = read(work / 'final_protocol.json')
    splits, seal = frozen_data(work)
    if protocol['data_hash'] != seal['data_hash'] or protocol['code_hash'] != code_hash():
        raise ValueError('Final protocol integrity mismatch')
    for model in protocol['models']:
        evaluate(work, model, splits['test'], work / 'evaluations' / f'final-{model}-base.json', generation=generation)
        for arm in ('clean', 'augmented'):
            selected = protocol['selections'][model]['arms'][arm]['selected']
            for seed in protocol['seeds']:
                run_id = f'final-{model}-{arm}-{seed}'
                folder = train(work, model, arm, seed, selected['lr'], selected['epochs'], run_id)
                evaluate(work, model, splits['test'], work / 'evaluations' / (run_id + '.json'),
                         adapter=folder / 'adapter', generation=generation)
