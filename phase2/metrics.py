"""Question-paired metrics and confidence intervals; no GPU needed."""
import csv
import math
from collections import defaultdict
from pathlib import Path

from .common import read, write


def group(results):
    grouped = defaultdict(dict)
    for r in results:
        if r['axis'] in grouped[r['id']]:
            raise ValueError('Duplicate prediction')
        grouped[r['id']][r['axis']] = r
        if r['correct'] != (r['answer'] == r['gold']):
            raise ValueError('Prediction correctness flag disagrees with gold')
    if any('original' not in r for r in grouped.values()):
        raise ValueError('Missing original predictions')
    return dict(grouped)


def summarize(results):
    groups = group(results)
    out = {'questions': len(groups), 'axes': {}}
    for axis in ('original', 'lexical', 'syntactic', 'pragmatic'):
        pairs = [(r['original'], r[axis]) for r in groups.values() if axis in r]
        if not pairs:
            continue
        n = len(pairs)
        correct = sum(p['correct'] for _, p in pairs)
        eligible = sum(o['correct'] for o, _ in pairs)
        flips = sum(o['correct'] and not p['correct'] for o, p in pairs)
        out['axes'][axis] = {'n': n, 'correct': correct, 'accuracy': correct / n,
                'joint_correct': sum(o['correct'] and p['correct'] for o, p in pairs),
                'joint_accuracy': sum(o['correct'] and p['correct'] for o, p in pairs) / n,
                'eligible': eligible, 'flips': flips, 'flip_rate': flips / eligible if eligible else None,
                'unconditional_flips': flips / n,
                'agreement': sum(o['answer'] == p['answer'] for o, p in pairs) / n}
        generated = [p for _, p in pairs if 'generated_answer' in p]
        if generated:
            out['axes'][axis].update(generation_n=len(generated),
                generation_accuracy=sum(p['generated_correct'] for p in generated) / len(generated),
                invalid_rate=sum(p['generated_answer'] == 'INVALID' for p in generated) / len(generated))
    triple = [r for r in groups.values() if all(a in r for a in ('lexical', 'syntactic', 'pragmatic'))]
    out['tri_axis_n'] = len(triple)
    out['tri_axis_joint_accuracy'] = (sum(all(r[a]['correct'] for a in ('original', 'lexical', 'syntactic', 'pragmatic'))
                                               for r in triple) / len(triple)) if triple else None
    return out


def paired(left, right, endpoint='joint', samples=10000, seed=42):
    import numpy as np
    from scipy.stats import binomtest
    a, b = group(left), group(right)
    if set(a) != set(b) or any(set(a[k]) != set(b[k]) for k in a):
        raise ValueError('Paired cohorts/axis coverage differ')
    for k in a:
        if any(a[k][axis]['gold'] != b[k][axis]['gold'] for axis in a[k]):
            raise ValueError('Gold labels differ between arms')
    keys = sorted(k for k in a if endpoint == 'original' or 'syntactic' in a[k])
    if not keys:
        raise ValueError('Empty paired endpoint')
    def value(g):
        return g['original']['correct'] if endpoint == 'original' else (g['original']['correct'] and g['syntactic']['correct'])
    av = np.array([value(a[k]) for k in keys], dtype=int)
    bv = np.array([value(b[k]) for k in keys], dtype=int)
    delta = bv - av
    # Resample underlying questions, never individual prompt variants.
    rng = np.random.default_rng(seed)
    distribution = []
    for start in range(0, samples, 200):
        indices = rng.integers(0, len(keys), (min(200, samples - start), len(keys)))
        distribution.extend(delta[indices].mean(axis=1).tolist())
    losses, gains = int(((av == 1) & (bv == 0)).sum()), int(((av == 0) & (bv == 1)).sum())
    common = [k for k in keys if a[k]['original']['correct'] and b[k]['original']['correct'] and 'syntactic' in a[k]]
    return {'n': len(keys), 'delta': float(delta.mean()),
            'ci95': np.quantile(distribution, [0.025, 0.975]).tolist(), 'losses': losses, 'gains': gains,
            'p': float(binomtest(gains, gains + losses, 0.5).pvalue) if gains + losses else 1.0,
            'common_original_correct_n': len(common),
            'common_cohort_flip_difference': (sum(not b[k]['syntactic']['correct'] for k in common) -
                 sum(not a[k]['syntactic']['correct'] for k in common)) / len(common) if common else None}


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    corrected, previous = [0.0] * len(values), 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, values[i] * (len(values) - rank)))
        corrected[i] = previous
    return corrected


def report(work):
    import numpy as np
    work = Path(work)
    protocol = read(work / 'final_protocol.json')
    from .common import frozen_data
    _, seal = frozen_data(work)
    if protocol['data_hash'] != seal['data_hash']:
        raise ValueError('Final protocol/data mismatch')
    results = {}
    tables, comparisons, breakdowns = [], [], []
    for model in protocol['models']:
        base_file = read(work / 'evaluations' / f'final-{model}-base.json')
        if not base_file['complete']:
            raise ValueError('Incomplete base evaluation')
        base = base_file['results']
        results[(model, 'base', 0)] = base
        for arm in ('clean', 'augmented'):
            for seed in protocol['seeds']:
                file = read(work / 'evaluations' / f'final-{model}-{arm}-{seed}.json')
                if not file['complete']:
                    raise ValueError('Incomplete trained evaluation')
                results[(model, arm, seed)] = file['results']
        for (m, arm, seed), rows in list(results.items()):
            if m != model:
                continue
            metrics = summarize(rows)
            for axis, vals in metrics['axes'].items():
                tables.append({'model': model, 'arm': arm, 'seed': seed, 'axis': axis, **vals})
            for field in ('subject', 'family'):
                buckets = defaultdict(list)
                for r in rows:
                    buckets[(r[field], r['axis'])].append(r)
                for (value, axis), predictions in buckets.items():
                    breakdowns.append({'model': model, 'arm': arm, 'seed': seed,
                        'grouping': field, 'group': value, 'axis': axis, 'n': len(predictions),
                        'accuracy': sum(r['correct'] for r in predictions) / len(predictions)})
        for seed in protocol['seeds']:
            augmented = results[(model, 'augmented', seed)]
            for comparator in ('base', 'clean'):
                reference = base if comparator == 'base' else results[(model, 'clean', seed)]
                stat = paired(reference, augmented, samples=protocol['bootstrap_samples'])
                clean_stat = paired(reference, augmented, endpoint='original', samples=protocol['bootstrap_samples'])
                comparisons.append({'model': model, 'seed': seed, 'comparison': comparator + '_to_augmented',
                                    **stat, 'original_accuracy_comparison': clean_stat})
    # Explicit family includes every seed/model/comparator joint test.
    adjusted = holm([r['p'] for r in comparisons])
    for row, p in zip(comparisons, adjusted):
        row['holm_p'] = p
        row['positive_joint_evidence'] = row['delta'] > 0 and p < 0.05
        row['clean_noninferiority_supported'] = row['original_accuracy_comparison']['ci95'][0] > -protocol['clean_accuracy_margin']
    # Seed-averaged effect: bootstrap questions with seeds retained within each group.
    aggregate = []
    rng = np.random.default_rng(42)
    for model in protocol['models']:
        for comparator in ('base', 'clean'):
            differences = []
            for seed in protocol['seeds']:
                a = group(results[(model, comparator, 0 if comparator == 'base' else seed)])
                b = group(results[(model, 'augmented', seed)])
                if set(a) != set(b):
                    raise ValueError('Seed cohorts differ')
                keys = sorted(k for k in a if 'syntactic' in a[k])
                differences.append([int(b[k]['original']['correct'] and b[k]['syntactic']['correct']) -
                                    int(a[k]['original']['correct'] and a[k]['syntactic']['correct']) for k in keys])
            averaged = np.array(differences).mean(axis=0)
            boot = []
            for start in range(0, protocol['bootstrap_samples'], 200):
                idx = rng.integers(0, len(averaged), (min(200, protocol['bootstrap_samples'] - start), len(averaged)))
                boot.extend(averaged[idx].mean(axis=1).tolist())
            aggregate.append({'model': model, 'comparison': comparator + '_to_augmented',
                'mean_delta': float(averaged.mean()), 'question_bootstrap_ci95': np.quantile(boot, [0.025, 0.975]).tolist(),
                'seed_deltas': np.array(differences).mean(axis=1).tolist(),
                'seed_sd': float(np.std(np.array(differences).mean(axis=1), ddof=1)) if len(differences) > 1 else None})
    write(work / 'reports/statistics.json', {'comparisons': comparisons, 'seed_averaged': aggregate,
            'multiplicity_family': 'joint endpoint: all model/seed/comparator tests',
            'caution': 'Question bootstrap conditions on the trained seeds. It does not estimate uncertainty over all possible training seeds.'})
    folder = work / 'reports'
    with (folder / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        fields = list(dict.fromkeys(k for r in tables for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(tables)
    with (folder / 'breakdowns.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(breakdowns[0]))
        writer.writeheader()
        writer.writerows(breakdowns)
    lines = ['# Phase 2 results', '', 'Generated from complete frozen final evaluations. Historical generation scores use a different scoring protocol.', '',
             '| Model | Arm | Seed | Original accuracy | Syntactic accuracy | Joint accuracy | Syntactic flip rate |',
             '|---|---|---:|---:|---:|---:|---:|']
    if (work / 'REPAIR_PROTOCOL.json').exists():
        repair = read(work / 'REPAIR_PROTOCOL.json')
        lines[3:3] = ['## Dataset protocol', '', repair['subject_scope'], '', repair['development_sources'], '',
                      repair['validation'], '', repair['limitation'], '',
                      'Selection used syntax eligibility before model results. Report actual frozen counts and rule-family coverage, not planned target counts.', '']
    for key, rows in results.items():
        m = summarize(rows)
        o, s = m['axes']['original'], m['axes']['syntactic']
        flip = f"{s['flip_rate']:.2%}" if s['flip_rate'] is not None else 'undefined'
        lines.append(f'| {key[0]} | {key[1]} | {key[2]} | {o["accuracy"]:.2%} | {s["accuracy"]:.2%} | {s["joint_accuracy"]:.2%} | {flip} |')
    lines += ['', '## Paired evidence', '', '| Model | Seed | Comparison | Joint delta | 95% CI | Holm p | Clean noninferiority supported |',
              '|---|---:|---|---:|---|---:|---|']
    for r in comparisons:
        lines.append(f'| {r["model"]} | {r["seed"]} | {r["comparison"]} | {r["delta"]:+.2%} | [{r["ci95"][0]:+.2%}, {r["ci95"][1]:+.2%}] | {r["holm_p"]:.4g} | {r["clean_noninferiority_supported"]} |')
    lines += ['', '## Interpretation limits', '', 'A positive change versus base alone does not isolate an augmentation effect. Compare augmented with the clean control. Report each model and each seed, including regressions. Review confidence intervals before claiming improved robustness or preserved clean accuracy.', '',
              'Report training exclusions, source coverage, perturbation acceptance and review procedure from data/seal.json, data/source_audit.json, data/review.csv and run manifests. Identify AI-assisted review as such. Base-model pretraining contamination is unknown.']
    (folder / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # Machine-produced LaTeX table for the paper, not a fabricated paper narrative.
    latex = ['\\begin{tabular}{llrrr}', '\\hline', 'Model & Arm & Seed & Clean & Joint \\\\', '\\hline']
    for key, rows in results.items():
        m = summarize(rows)
        latex.append(f'{key[0]} & {key[1]} & {key[2]} & {100*m["axes"]["original"]["accuracy"]:.1f} & {100*m["axes"]["syntactic"]["joint_accuracy"]:.1f} ' + r'\\')
    (folder / 'table.tex').write_text('\n'.join(latex + ['\\hline', '\\end{tabular}']) + '\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, r in enumerate(aggregate):
        lo, hi = r['question_bootstrap_ci95']
        ax.plot([100*lo, 100*hi], [i, i], color='black')
        ax.scatter([100*r['mean_delta']], [i])
    ax.set_yticks(range(len(aggregate)), [r['model'] + ': ' + r['comparison'] for r in aggregate])
    ax.axvline(0, color='grey', linestyle='--')
    ax.set_xlabel('Joint accuracy change (percentage points); question bootstrap 95% CI')
    fig.tight_layout()
    fig.savefig(folder / 'joint_improvement.png', dpi=300)
    fig.savefig(folder / 'joint_improvement.pdf')
    plt.close(fig)
