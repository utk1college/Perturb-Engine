"""Development gates and final evaluation with no test-driven selection."""
from pathlib import Path

from phase2.common import adapter_hash, digest, read, stamp, write
from .common import ARMS, SYNTAX_AXES, code_hash, frozen, guard_source, immutable
from .learning import evaluate, train
from .metrics import summarize


def qualify(work):
    work = Path(work)
    cfg = guard_source(work)['config']
    splits, seal = frozen(work, qualification=True)
    stats = {}
    for model in cfg['models']:
        rows = evaluate(work, model, splits['qualification'], work / 'evaluations' / f'qualification-{model}.json')
        stats[model] = summarize(rows)
    families = {r['variants'][a]['family'] for r in splits['qualification'] for a in SYNTAX_AXES}
    accepted = (len(families) >= cfg['qualification_min_types'] and
                all(s['failure_questions'] >= cfg['qualification_min_failures_per_model'] for s in stats.values()))
    gate = {'accepted': accepted, 'data_hash': seal['data_hash'], 'statistics': stats,
            'perturbation_types': sorted(families),
            'criteria': (f'At least {cfg["qualification_min_types"]} perturbation types and '
                         f'{cfg["qualification_min_failures_per_model"]} original-correct/any-perturbation-wrong questions per base model.'),
            'message': 'Proceed to main data generation' if accepted else 'Pause: low headroom or narrow coverage. Send qualification statistics for diagnosis; do not alter final examples to force failures.'}
    immutable(work / 'qualification_gate.json', gate)
    print(gate['message'], flush=True)


def qualification_decision(work, reason):
    """Explicit, logged scope decision; never replaces failed semantic reviews."""
    work = Path(work)
    guard_source(work)
    gate = read(work / 'qualification_gate.json')
    if gate['accepted']:
        print('Qualification already passed.', flush=True)
        return
    if len(reason.strip()) < 30:
        raise ValueError('Record a substantive explanation of why the low-headroom study is still scientifically useful')
    if (work / 'data/train.bank.json').exists():
        raise ValueError('Main generation has already started; qualification decision is closed')
    gate.update(accepted=True, limited_headroom_decision={'reason': reason.strip(), 'created': stamp()})
    write(work / 'qualification_gate.json', gate)


def select_candidates(work, model, prefix, size, options):
    work = Path(work)
    cfg = guard_source(work)['config']
    splits, seal = frozen(work)
    base_rows = evaluate(work, model, splits['dev'], work / 'evaluations' / f'dev-{model}-base.json')
    floor = summarize(base_rows)['original_accuracy'] - cfg['clean_accuracy_margin']
    selections = {}
    for arm in ARMS:
        candidates = []
        for lr, weight in options[arm]:
            run_id = f'{prefix}-{model}-{arm}-{lr:g}-js{weight:g}'
            folder = train(work, model, arm, 42, lr, weight, run_id, size=size)
            run_manifest = read(folder / 'manifest.json')
            if not run_manifest['reload_parity']:
                raise ValueError('Run lacks reload proof')
            checkpoints = sorted((folder / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
            for cp in checkpoints:
                results = evaluate(work, model, splits['dev'], work / 'evaluations' / f'{run_id}-{cp.name}.json', cp)
                epoch = read(cp / 'trainer_state.json')['epoch']
                if abs(epoch - round(epoch)) > .001 or epoch < 1:
                    continue
                metric = summarize(results)
                candidates.append({'lr': lr, 'lambda': weight, 'epochs': int(round(epoch)),
                     'checkpoint': cp.relative_to(work).as_posix(), 'checkpoint_hash': adapter_hash(cp),
                     'run_manifest_hash': digest(run_manifest), 'metric': metric,
                     'evaluation': f'{run_id}-{cp.name}.json'})
        feasible = [c for c in candidates if c['metric']['original_accuracy'] >= floor]
        if not feasible:
            write(work / 'selections' / f'{prefix}-{model}-{arm}-failed.json', candidates)
            raise ValueError(f'No {arm} checkpoint meets development original-accuracy guardrail')
        best = max(feasible, key=lambda c: (c['metric']['joint_accuracy'], c['metric']['original_accuracy'], -c['epochs'], -c['lr'], -c['lambda']))
        selections[arm] = {'selected': best, 'candidates': candidates}
    result = {'model': model, 'data_hash': seal['data_hash'], 'code_hash': code_hash(), 'original_floor': floor,
              'training_size': size or len(splits['train']), 'arms': selections, 'selected_on': 'dev only'}
    immutable(work / 'selections' / f'{prefix}-{model}.json', result)
    return result


def smoke(work, model):
    work = Path(work)
    cfg = guard_source(work)['config']
    train(work, model, 'consistency', 42, 5e-5, cfg['consistency_weights'][0], f'smoke-{model}', size=4, max_steps=10)


def pilot(work):
    work = Path(work)
    cfg = guard_source(work)['config']
    if not read(work / 'qualification_gate.json')['accepted']:
        raise ValueError('Qualification is not accepted')
    smoke(work, 'qwen')
    options = {a: [(5e-5, .1 if a == 'consistency' else 0)] for a in ARMS}
    result = select_candidates(work, 'qwen', 'pilot', cfg['pilot_size'], options)
    m = {a: result['arms'][a]['selected']['metric'] for a in ARMS}
    accepted = m['consistency']['joint_accuracy'] > m['clean']['joint_accuracy'] and m['consistency']['joint_accuracy'] >= m['augmented']['joint_accuracy']
    gate = {'accepted': accepted, 'data_hash': result['data_hash'], 'code_hash': code_hash(), 'metrics': m,
            'criteria': 'Consistency exceeds clean joint accuracy and is at least augmented joint accuracy, after the original-accuracy guardrail.',
            'message': 'Pilot passed; main tuning is available.' if accepted else 'Pilot shows no advantage over controls. Pause and inspect pilot selections; full tuning is blocked.'}
    immutable(work / 'pilot_gate.json', gate)
    print(gate['message'], flush=True)


def require_pilot(work):
    _, seal = frozen(work)
    gate = read(Path(work) / 'pilot_gate.json')
    if not gate['accepted'] or gate['data_hash'] != seal['data_hash'] or gate['code_hash'] != code_hash():
        raise ValueError('An accepted matching pilot is required before main tuning/final execution')


def tune(work, model):
    work = Path(work)
    cfg = guard_source(work)['config']
    require_pilot(work)
    if (work / 'final_protocol.json').exists():
        raise ValueError('Final protocol sealed; tuning is closed')
    smoke(work, model)
    options = {a: [(lr, weight) for lr in cfg['learning_rates']
                  for weight in (cfg['consistency_weights'] if a == 'consistency' else [0])] for a in ARMS}
    select_candidates(work, model, 'tune', None, options)


def seal_final(work):
    work = Path(work)
    cfg = guard_source(work)['config']
    require_pilot(work)
    _, seal = frozen(work)
    selections = {m: read(work / 'selections' / f'tune-{m}.json') for m in cfg['models']}
    for result in selections.values():
        if result['data_hash'] != seal['data_hash'] or result['code_hash'] != code_hash():
            raise ValueError('Selection differs from frozen data/source')
        for arm in ARMS:
            selected = result['arms'][arm]['selected']
            if adapter_hash(work / selected['checkpoint']) != selected['checkpoint_hash']:
                raise ValueError('Selected adapter changed')
    immutable(work / 'final_protocol.json', {'data_hash': seal['data_hash'], 'code_hash': code_hash(), 'models': list(cfg['models']),
       'seeds': cfg['seeds'], 'selections': selections, 'primary_endpoint': 'Original and both meaning-preserving perturbations correct',
       'primary_comparisons': 'Consistency versus clean/augmented; primary test; two models; Holm across four tests',
       'uncertainty': 'Question bootstrap/sign randomization conditions on trained seeds; report seed variability separately'})
    print('Final protocol sealed. Test evaluation can now begin.', flush=True)


def final(work):
    work = Path(work)
    cfg = guard_source(work)['config']
    require_pilot(work)
    splits, seal = frozen(work)
    protocol = read(work / 'final_protocol.json')
    if protocol['data_hash'] != seal['data_hash'] or protocol['code_hash'] != code_hash():
        raise ValueError('Final protocol changed')
    for model in cfg['models']:
        for split in ('test', 'transfer'):
            evaluate(work, model, splits[split], work / 'evaluations' / f'final-{model}-base-0-{split}.json')
        for arm in ARMS:
            selected = protocol['selections'][model]['arms'][arm]['selected']
            for seed in cfg['seeds']:
                run_id = f'final-{model}-{arm}-{seed}'
                # Epoch selection is immutable but config epochs stays at its tuning maximum.
                folder = train_selected(work, model, arm, seed, selected, run_id)
                for split in ('test', 'transfer'):
                    evaluate(work, model, splits[split], work / 'evaluations' / f'{run_id}-{split}.json', folder / 'adapter')


def train_selected(work, model, arm, seed, selected, run_id):
    # Pass the selected epoch count explicitly; never mutate the pinned lock.
    return train(work, model, arm, seed, selected['lr'], selected['lambda'], run_id, epochs=selected['epochs'])
