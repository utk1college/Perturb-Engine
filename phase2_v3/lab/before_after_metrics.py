"""Paired source-question analysis for the augmented-versus-base experiment."""
import numpy as np

from phase2_v3.common import SYNTAX_AXES
from phase2_v3.metrics import groups

METRICS = ('original_accuracy', 'perturbed_accuracy', 'joint_accuracy',
           'flip_rate', 'answer_change_rate')
AXES = ('original',) + SYNTAX_AXES


def arrays(rows, keys=None):
    grouped = groups(rows)
    keys = sorted(grouped) if keys is None else keys
    if set(grouped) != set(keys):
        raise ValueError('Before/after question IDs differ')
    correct = np.array([[grouped[k][a]['correct'] for a in AXES] for k in keys], dtype=bool)
    answers = np.array([[grouped[k][a]['answer'] for a in AXES] for k in keys])
    return keys, correct, answers, [grouped[k]['original']['gold'] for k in keys]


def measurements(correct, answers):
    """Last two dimensions are source questions and their three presentations."""
    original = correct[..., 0]
    rewrites = correct[..., 1:]
    eligible = original.sum(axis=-1)
    flips = (original[..., None] & ~rewrites).sum(axis=(-2, -1))
    flip_rate = np.full(np.shape(eligible), np.nan, dtype=float)
    np.divide(flips, 2 * eligible, out=flip_rate, where=eligible > 0)
    return np.stack((original.mean(axis=-1), rewrites.mean(axis=(-2, -1)),
                     correct.all(axis=-1).mean(axis=-1), flip_rate,
                     (answers[..., 1:] != answers[..., :1]).mean(axis=(-2, -1))), axis=-1)


def finite(value):
    return float(value) if np.isfinite(value) else None


def describe(rows):
    _, correct, answers, _ = arrays(rows)
    return dict(zip(METRICS, map(finite, measurements(correct, answers))))


def classify(joint_ci, original_ci, margin):
    if joint_ci is None or original_ci is None:
        return 'inconclusive'
    if joint_ci[1] < 0 or original_ci[1] < -margin:
        return 'deteriorated'
    if joint_ci[0] > 0 and original_ci[0] > -margin:
        return 'improved'
    return 'inconclusive'


def compare(base, after, seeds, samples=10000, margin=.01, bootstrap_seed=42):
    """Resample IDs jointly across base, every seed and all three presentations."""
    if len(after) != len(seeds) or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('One distinct final run per seed is required')
    if samples < 1:
        raise ValueError('Bootstrap sample count must be positive')
    keys, bc, ba, gold = arrays(base)
    ac, aa = [], []
    for rows in after:
        _, correct, answers, other_gold = arrays(rows, keys)
        if other_gold != gold:
            raise ValueError('Before/after gold answers differ')
        ac.append(correct)
        aa.append(answers)
    ac, aa = np.stack(ac), np.stack(aa)
    before = measurements(bc, ba)
    per_seed = measurements(ac, aa)
    # Undefined flip rates remain undefined; never silently omit a seed.
    average = per_seed.mean(axis=0)
    draws, per_seed_draws = [], []
    rng = np.random.default_rng(bootstrap_seed)
    for start in range(0, samples, 100):
        ids = rng.integers(0, len(keys), size=(min(100, samples - start), len(keys)))
        before_draw = measurements(bc[ids], ba[ids])
        after_draw = measurements(ac[:, ids], aa[:, ids])
        differences = after_draw - before_draw[None, ...]
        per_seed_draws.append(differences)
        draws.append(differences.mean(axis=0))
    draws = np.concatenate(draws, axis=0)
    per_seed_draws = np.concatenate(per_seed_draws, axis=1)

    def interval(values):
        valid = np.isfinite(values)
        # An undefined conditional metric does not get a partial-bootstrap CI.
        ci = np.quantile(values, [.025, .975]).tolist() if valid.all() else None
        return ci, int(valid.sum())

    metrics = {}
    for i, name in enumerate(METRICS):
        ci, valid = interval(draws[:, i])
        by_seed = []
        for j, seed in enumerate(seeds):
            seed_ci, seed_valid = interval(per_seed_draws[j, :, i])
            by_seed.append({'seed': seed, 'after': finite(per_seed[j, i]),
                            'delta': finite(per_seed[j, i] - before[i]),
                            'ci95': seed_ci, 'valid_bootstrap_draws': seed_valid})
        metrics[name] = {
            'before': finite(before[i]), 'after_mean': finite(average[i]),
            'delta': finite(average[i] - before[i]), 'ci95': ci,
            'after_seed_sd': finite(per_seed[:, i].std(ddof=1)),
            'after_seed_min': finite(per_seed[:, i].min()),
            'after_seed_max': finite(per_seed[:, i].max()),
            'per_seed': by_seed, 'valid_bootstrap_draws': valid,
        }
    outcome = classify(metrics['joint_accuracy']['ci95'], metrics['original_accuracy']['ci95'], margin)
    return {'n': len(keys), 'presentations_per_model_run': 3 * len(keys),
            'seeds': seeds, 'metrics': metrics, 'outcome': outcome,
            'original_accuracy_noninferiority_margin': margin,
            'bootstrap_samples': samples, 'bootstrap_seed': bootstrap_seed,
            'uncertainty': 'Paired percentile bootstrap over source questions, conditional on the three trained seeds. '
                           'Each draw keeps all views and seeds together. Seed SD/range are reported separately. '
                           'Intervals are per model and metric; there is no pooled or family-wide significance claim.'}
