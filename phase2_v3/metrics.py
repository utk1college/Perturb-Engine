"""Underlying questions are the unit of evaluation and uncertainty."""
import csv
from collections import defaultdict
from pathlib import Path

from phase2.common import digest, read, write
from phase2.metrics import holm
from .common import ARMS, SYNTAX_AXES, evaluation_axes, frozen, guard_source


def groups(rows):
    result = defaultdict(dict)
    for r in rows:
        if r['axis'] in result[r['id']] or r['correct'] != (r['answer'] == r['gold']):
            raise ValueError('Duplicate prediction or incorrect correctness flag')
        result[r['id']][r['axis']] = r
    for g in result.values():
        if set(g) != {'original', *SYNTAX_AXES} or len({r['gold'] for r in g.values()}) != 1:
            raise ValueError('Question coverage/gold mismatch')
    if not result:
        raise ValueError('Empty evaluation')
    return dict(result)


def joint(group):
    return all(group[a]['correct'] for a in ('original',) + SYNTAX_AXES)


def summarize(rows):
    data = groups(rows)
    n = len(data)
    original = sum(g['original']['correct'] for g in data.values())
    result = {'n': n, 'original_correct': original, 'original_accuracy': original / n,
              'joint_correct': sum(joint(g) for g in data.values())}
    result['joint_accuracy'] = result['joint_correct'] / n
    result['rewritten_accuracy'] = sum(g[a]['correct'] for g in data.values() for a in SYNTAX_AXES) / (2 * n)
    result['overall_accuracy'] = sum(g[a]['correct'] for g in data.values() for a in ('original',) + SYNTAX_AXES) / (3 * n)
    result['three_view_agreement'] = sum(len({g[a]['answer'] for a in ('original',) + SYNTAX_AXES}) == 1 for g in data.values()) / n
    result['consistent_wrong_questions'] = sum(not g['original']['correct'] and len({g[a]['answer'] for a in ('original',) + SYNTAX_AXES}) == 1 for g in data.values())
    result['axes'] = {}
    result['failure_questions'] = sum(g['original']['correct'] and any(not g[a]['correct'] for a in SYNTAX_AXES) for g in data.values())
    for axis in SYNTAX_AXES:
        changed = sum(g['original']['answer'] != g[axis]['answer'] for g in data.values())
        flips = sum(g['original']['correct'] and not g[axis]['correct'] for g in data.values())
        result['axes'][axis] = {'accuracy': sum(g[axis]['correct'] for g in data.values()) / n,
          'joint_accuracy': sum(g['original']['correct'] and g[axis]['correct'] for g in data.values()) / n,
          'flips': flips, 'eligible': original, 'flip_rate': flips / original if original else None,
          'prediction_change_rate': changed / n,
          'legacy_churn_rate': (sum(g['original']['answer'] != g[axis]['answer'] and not g[axis]['correct'] for g in data.values()) / changed) if changed else None}
    by_family = defaultdict(list)
    for g in data.values():
        for a in SYNTAX_AXES:
            by_family[g[a]['family']].append((g['original'], g[a]))
    result['families'] = {f: {'pairs': len(pairs), 'question_groups': len({o['id'] for o, _ in pairs}),
                            'pair_joint_accuracy': sum(o['correct'] and v['correct'] for o, v in pairs) / len(pairs)}
                          for f, pairs in by_family.items()}
    return result


def compare(lefts, rights, samples=10000, seed=42):
    import numpy as np
    if not lefts or len(lefts) != len(rights):
        raise ValueError('Comparisons require matching nonempty seed lists')
    lefts, rights = [groups(x) for x in lefts], [groups(x) for x in rights]
    keys = sorted(lefts[0])
    joint, original, flip = [], [], []
    for a, b in zip(lefts, rights):
        if set(a) != set(keys) or set(b) != set(keys):
            raise ValueError('Comparison cohorts differ')
        if any(a[k]['original']['gold'] != b[k]['original']['gold'] for k in keys):
            raise ValueError('Comparison gold differs')
        joint.append([int(all(b[k][v]['correct'] for v in ('original',) + SYNTAX_AXES)) - int(all(a[k][v]['correct'] for v in ('original',) + SYNTAX_AXES)) for k in keys])
        original.append([int(b[k]['original']['correct']) - int(a[k]['original']['correct']) for k in keys])
        common = [k for k in keys if a[k]['original']['correct'] and b[k]['original']['correct']]
        flip.append({'common_original_correct': len(common),
                     'any_rewrite_flip_difference': (sum(any(not b[k][v]['correct'] for v in SYNTAX_AXES) - any(not a[k][v]['correct'] for v in SYNTAX_AXES) for k in common) / len(common)) if common else None})
    rng = np.random.default_rng(seed)
    def intervals(array):
        values = np.asarray(array, dtype=float)
        averaged = values.mean(0)
        boot, null = [], []
        for start in range(0, samples, 200):
            size = min(200, samples - start)
            indices = rng.integers(0, len(keys), (size, len(keys)))
            boot.extend(averaged[indices].mean(1).tolist())
            signs = rng.choice([-1, 1], size=(size, len(keys)))
            null.extend((averaged * signs).mean(1).tolist())
        observed = float(averaged.mean())
        return {'mean_delta': observed, 'ci95': np.quantile(boot, [.025, .975]).tolist(),
                'seed_deltas': values.mean(1).tolist(),
                'seed_sd': float(values.mean(1).std(ddof=1)) if len(values) > 1 else None,
                'randomization_p': (1 + sum(abs(x) >= abs(observed) - 1e-12 for x in null)) / (1 + samples)}
    return {'n': len(keys), 'seeds': len(lefts), 'joint': intervals(joint), 'original': intervals(original),
            'common_cohort_flips': flip,
            'uncertainty': 'Question bootstrap and paired question sign randomization, conditional on these trained seeds. Seeds/variants are not independent questions.'}


def report(work):
    work = Path(work)
    lock = guard_source(work)
    cfg = lock['config']
    splits, seal = frozen(work)
    protocol = read(work / 'final_protocol.json')
    from .common import code_hash
    if protocol['data_hash'] != seal['data_hash'] or protocol['code_hash'] != code_hash():
        raise ValueError('Final protocol differs')
    tables, tests, detailed = [], [], {}
    for model in cfg['models']:
        for split in ('test', 'transfer'):
            predictions = {}
            for arm in ('base',) + ARMS:
                seeds = [0] if arm == 'base' else cfg['seeds']
                for seed in seeds:
                    path = work / 'evaluations' / f'final-{model}-{arm}-{seed}-{split}.json'
                    file = read(path)
                    if not file['complete']:
                        raise ValueError('Final evaluation is incomplete')
                    expected = {(r['id'], a) for r in splits[split] for a in evaluation_axes(r)}
                    actual = {(r['id'], r['axis']) for r in file['results']}
                    gold = {r['id']: r['answer'] for r in splits[split]}
                    if actual != expected or len(actual) != len(file['results']) or any(r['gold'] != gold[r['id']] for r in file['results']):
                        raise ValueError('Final evaluation coverage/gold mismatch')
                    if file['identity']['data_hash'] != digest(splits[split]) or file['identity']['code_hash'] != code_hash() or file['identity']['model'] != lock['models'][model]:
                        raise ValueError('Final evaluation identity mismatch')
                    predictions[arm, seed] = file['results']
                    m = summarize(file['results'])
                    detailed[path.stem] = m
                    tables.append({'model': model, 'split': split, 'arm': arm, 'seed': seed,
                                   **{k: m[k] for k in ('n', 'original_accuracy', 'rewritten_accuracy', 'joint_accuracy', 'failure_questions')}})
            for comparator in ('clean', 'augmented', 'base'):
                a = [predictions[comparator, 0 if comparator == 'base' else s] for s in cfg['seeds']]
                b = [predictions['consistency', s] for s in cfg['seeds']]
                tests.append({'model': model, 'split': split, 'comparator': comparator,
                              'primary': split == 'test' and comparator in ('clean', 'augmented'),
                              **compare(a, b, cfg['bootstrap_samples'])})
    primary = [t for t in tests if t['primary']]
    for t, adjusted in zip(primary, holm([t['joint']['randomization_p'] for t in primary])):
        t['holm_p'] = adjusted
        t['positive_joint_evidence'] = t['joint']['mean_delta'] > 0 and adjusted < .05 and t['joint']['ci95'][0] > 0
        t['original_noninferiority_supported'] = t['original']['ci95'][0] > -cfg['clean_accuracy_margin']
    folder = work / 'reports'
    write(folder / 'statistics.json', {'protocol': protocol, 'comparisons': tests, 'per_run': detailed,
          'multiplicity_family': 'Four primary comparisons: consistency versus clean/augmented on primary test, for both models. Transfer/base comparisons exploratory.'})
    with (folder / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(tables[0]))
        writer.writeheader()
        writer.writerows(tables)
    lines = ['# Phase 2 v3 results', '', 'Three-view joint accuracy requires original and BOTH rewrites correct.', '',
             '| Model | Split | Arm | Seed | Questions | Original | Rewrite mean | Joint |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in tables:
        lines.append(f'| {r["model"]} | {r["split"]} | {r["arm"]} | {r["seed"]} | {r["n"]} | {r["original_accuracy"]:.2%} | {r["rewritten_accuracy"]:.2%} | {r["joint_accuracy"]:.2%} |')
    lines += ['', '## Primary comparisons', '', '| Model | Comparator | Joint change | 95% CI | Holm p |', '|---|---|---:|---|---:|']
    for t in primary:
        j = t['joint']
        lines.append(f'| {t["model"]} | {t["comparator"]} | {j["mean_delta"]:+.2%} | [{j["ci95"][0]:+.2%}, {j["ci95"][1]:+.2%}] | {t["holm_p"]:.4g} |')
    lines += ['', 'All seed results, regressions, family coverage, conditional flips, historical churn definitions and original-retention intervals are in statistics.json.', '',
              'Review provenance is retained in the review decisions. Model review is fallible. Report actual counts, source exclusions, generator dependence and unknown pretraining exposure. Development qualification/pilot results are exploratory. No publication claim follows automatically from a percentage gain.']
    (folder / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i, t in enumerate(primary):
        lo, hi = t['joint']['ci95']
        ax.plot([100 * lo, 100 * hi], [i, i], color='black')
        ax.scatter([100 * t['joint']['mean_delta']], [i])
    ax.set_yticks(range(len(primary)), [t['model'] + ': consistency vs ' + t['comparator'] for t in primary])
    ax.axvline(0, color='grey', linestyle='--')
    ax.set_xlabel('Three-view joint change (percentage points), question bootstrap 95% CI')
    fig.tight_layout()
    fig.savefig(folder / 'joint_improvement.png', dpi=300)
    fig.savefig(folder / 'joint_improvement.pdf')
    plt.close(fig)
    print('Reports:', folder, flush=True)
