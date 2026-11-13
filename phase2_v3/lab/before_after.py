"""Continue frozen v3 data as plain augmented fine-tuning versus unchanged models.

Run as python -m phase2_v3.lab.before_after --work ... all.
The original source lock, pilot decision, trainer and scorer are not modified.
"""
import argparse
import csv
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

from phase2.common import ROOT, adapter_hash, digest, environment, file_hash, messages, read, write
from phase2.data import DuplicateIndex
from phase2_v3.common import SYNTAX_AXES, code_hash, frozen, guard_source, immutable
from phase2_v3.learning import evaluate, train
from phase2_v3.metrics import summarize
from .before_after_metrics import AXES, METRICS, compare, describe

COUNTS = {'train': 1000, 'dev': 200, 'test': 500, 'transfer': 165, 'qualification': 97}
MODELS = ('qwen', 'llama')
SEEDS = [42, 123, 2026]
RATES = [2e-5, 5e-5, 1e-4]
PREFIX = 'before-after'


def folder(work):
    return Path(work) / 'before_after'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def source_files():
    # The old lock already includes both imported top-level packages. Extend it
    # to the continuation modules and launcher, which deliberately live in lab/.
    paths = list((ROOT / 'phase2').glob('*.py')) + list((ROOT / 'phase2_v3').glob('*.py'))
    paths += [ROOT / 'phase2/requirements.txt', ROOT / 'phase2_v3/config.json']
    paths += [ROOT / 'phase2_v3/lab' / name for name in
              ('before_after.py', 'before_after_metrics.py', 'BeforeAfter.ps1')]
    result = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)}
    for name, module in list(sys.modules.items()):
        if name.startswith(('phase2.', 'phase2_v3.')) and getattr(module, '__file__', None):
            path = Path(module.__file__).resolve()
            if path.suffix == '.py' and path.relative_to(ROOT).as_posix() not in result:
                raise ValueError(f'Imported project module is not hashed: {path}')
    return result


def copy_unchanged(source, destination):
    destination = Path(destination)
    if destination.exists():
        if file_hash(source) != file_hash(destination):
            raise ValueError(f'Existing preserved copy differs: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def split_audit(splits, vectors, threshold):
    """Check every retained view; semantic scores flag candidates for inspection."""
    import numpy as np
    texts, spans, provenance = [], {}, {}
    for role, records in splits.items():
        start = len(texts)
        for r in records:
            source = r.get('source', {})
            if source and ('upstream_id' in source or 'row' in source):
                key = (source['repo'], source.get('config'), source['split'],
                       str(source.get('upstream_id', source.get('row'))))
                if key in provenance and provenance[key] != role:
                    raise ValueError('Source question occurs in multiple partitions')
                provenance[key] = role
            for axis in AXES:
                text = r['question'] if axis == 'original' else r['variants'][axis]['text']
                texts.append({'role': role, 'id': r['id'], 'axis': axis, 'text': text})
        spans[role] = (start, len(texts))
    if vectors is not None and (len(vectors) != len(texts) or not np.isfinite(vectors).all()):
        raise ValueError('Invalid split-audit embeddings')
    findings = {}

    def add(i, j, kind, score=None):
        key = (min(i, j), max(i, j))
        item = findings.setdefault(key, {'left': texts[key[0]], 'right': texts[key[1]], 'checks': []})
        item['checks'].append(kind)
        if score is not None:
            item['cosine_similarity'] = float(score)

    roles = list(spans)
    for a, left in enumerate(roles):
        lo, hi = spans[left]
        for right in roles[a + 1:]:
            rlo, rhi = spans[right]
            index = DuplicateIndex()
            for j in range(rlo, rhi):
                index.add(texts[j]['text'], j)
            for i in range(lo, hi):
                match = index.find(texts[i]['text'])
                if match is not None:
                    add(i, match, 'exact_token_bag_or_bounded_fuzzy')
            if vectors is not None:
                for start in range(lo, hi, 128):
                    scores = vectors[start:min(start + 128, hi)] @ vectors[rlo:rhi].T
                    ii, jj = np.where(scores >= threshold)
                    for i, j in zip(ii.tolist(), jj.tolist()):
                        add(start + i, rlo + j, 'embedding_neighbor', scores[i, j])
    return {'presentations': len(texts), 'semantic_threshold': threshold,
            'near_duplicate_candidates': list(findings.values()),
            'policy': 'Exact group/text checks plus existing bounded lexical screening and pinned MPNet '
                      'cosine screening across all retained originals/rewrites and partitions. '
                      'Near-duplicate flags require inspection; these heuristics do not prove semantic uniqueness.'}


def audit(work, splits, lock):
    path = folder(work) / 'split_audit.json'
    identity = {'data_hash': digest(splits), 'encoder': lock['sbert'],
                'threshold': lock['config']['semantic_duplicate_threshold'],
                'implementation': digest(source_files())}
    if path.exists():
        result = read(path)
        if any(result['identity'].get(k) != identity[k] for k in ('data_hash', 'encoder', 'threshold')):
            raise ValueError('Existing split audit belongs to different data or encoder')
        if (result['identity'].get('implementation') != identity['implementation'] and
                not is_reviewed_nonduplicate(result, splits)):
            raise ValueError('Existing split audit belongs to different code')
    else:
        from sentence_transformers import SentenceTransformer
        texts = [r['question'] if a == 'original' else r['variants'][a]['text']
                 for records in splits.values() for r in records for a in AXES]
        encoder = SentenceTransformer(lock['sbert']['repo'], revision=lock['sbert']['revision'], device='cpu')
        vectors = encoder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        result = {'identity': identity, **split_audit(splits, vectors, identity['threshold'])}
        immutable(path, result)
    if result['near_duplicate_candidates']:
        if not is_reviewed_nonduplicate(result, splits):
            raise ValueError(f'Split audit flagged {len(result["near_duplicate_candidates"])} cross-split pairs. '
                             f'Inspect {path}; frozen data has not been changed.')
        pair = result['near_duplicate_candidates'][0]
        resolution = {'audit_hash': file_hash(path), 'pair': pair,
                      'decision': 'distinct_questions',
                      'reason': 'Human sperm cell and human zygote are different biological entities; '
                                'the questions have different correct chromosome counts. The bounded lexical '
                                'matcher flagged their shared wording. No question or rewrite was removed.',
                      'reviewed_on': '2026-10-15',
                      'review_source': 'Lab audit pair pasted by dataset owner in Codex chat'}
        immutable(folder(work) / 'split_audit_resolution.json', resolution)
    return file_hash(path)


def is_reviewed_nonduplicate(result, splits):
    """Adjudicate only the one observed fuzzy pair; retain its original audit."""
    pairs = result.get('near_duplicate_candidates', [])
    if len(pairs) != 1:
        return False
    pair = pairs[0]
    expected = {
        'left': {'role': 'qualification',
                 'id': '39196c962010b0aaa3f0cf2159ade5540cbac92711af9e26d6c10724f3d3dbdd',
                 'axis': 'perturbation_1',
                 'text': 'How many chromosomes are present in a human sperm cell?'},
        'right': {'role': 'dev',
                  'id': '6b1360e439c95be58d4cb504eb0cdae42bed3ab2a08b0f1b0750e62ea18fda83',
                  'axis': 'perturbation_2',
                  'text': 'How many chromosomes are present in a human zygote?'},
        'checks': ['exact_token_bag_or_bounded_fuzzy'],
    }
    if pair != expected:
        return False
    records = []
    for side in ('left', 'right'):
        spec = pair[side]
        matching = [r for r in splits[spec['role']] if r['id'] == spec['id'] and
                    r['variants'][spec['axis']]['text'] == spec['text']]
        if len(matching) != 1:
            return False
        records.append(matching[0])
    gold = [r['choices'][ord(r['answer']) - ord('A')].strip() for r in records]
    return (bool(re.search(r'\b23\b', gold[0])) and not re.search(r'\b46\b', gold[0]) and
            bool(re.search(r'\b46\b', gold[1])) and not re.search(r'\b23\b', gold[1]))


def setup(work):
    work = Path(work)
    if (folder(work) / 'protocol.json').exists():
        guard(work)
        print('Before/after protocol already frozen.', flush=True)
        return
    lock = guard_source(work)
    splits, seal = frozen(work)
    cfg = lock['config']
    if {s: len(rows) for s, rows in splits.items()} != COUNTS:
        raise ValueError('Frozen counts differ from the requested 1000/200/500/165 plus 97 qualification questions')
    if set(lock['models']) != set(MODELS) or cfg['seeds'] != SEEDS or cfg['epochs'] != 2:
        raise ValueError('Pinned models, seeds or epoch budget differ from this plan')
    if cfg['clean_accuracy_margin'] != .01:
        raise ValueError('Expected the existing 1-percentage-point original-accuracy margin')
    if (work / 'final_protocol.json').exists() or list((work / 'evaluations').glob('final-*.json')):
        raise ValueError('An earlier final protocol/evaluation exists; inspect it before claiming test was untouched')
    pilot = read(work / 'pilot_gate.json')
    if pilot['data_hash'] != seal['data_hash'] or pilot['code_hash'] != code_hash():
        raise ValueError('Pilot does not match frozen data/code')
    files = source_files()
    old_files = [p for p in files if '/lab/' not in p]
    tracked = set(git('ls-files').splitlines())
    pilot_selection = read(work / 'selections/pilot-qwen.json')
    pilot_checkpoint = Path(pilot_selection['arms']['augmented']['selected']['checkpoint'])
    if pilot_checkpoint.is_absolute() or '..' in pilot_checkpoint.parts:
        raise ValueError('Expected a repository-work-relative pilot checkpoint')
    pilot_manifest = read(work / pilot_checkpoint.parent.parent / 'manifest.json')
    commit = git('rev-parse', pilot_manifest['git_sha'] + '^{commit}')
    if not set(old_files) <= tracked or git('diff', commit, '--', *old_files):
        raise ValueError('Lab core source differs from the pilot Git commit; cannot tag an exact source commit')
    tag = f'phase2-before-after-lab-{commit[:12]}-{digest(files)[:12]}'
    if git('tag', '--list', tag):
        if git('rev-list', '-n', '1', tag) != commit:
            raise ValueError('Existing lab tag points elsewhere')
    else:
        git('tag', tag, commit)
    audit_hash = audit(work, splits, lock)
    history = [work / 'pilot_gate.json', work / 'selections/pilot-qwen.json']
    history += [p for p in (work / 'runs').glob('*/manifest.json') if not p.parent.name.startswith(PREFIX)]
    history_hashes = {}
    for p in history:
        if p.exists():
            relative = p.relative_to(work).as_posix()
            history_hashes[relative] = file_hash(p)
            copy_unchanged(p, folder(work) / 'appendix' / relative)
    for relative in files:
        copy_unchanged(ROOT / relative, folder(work) / 'source' / relative)
    protocol = {
        'version': 'plain-augmented-before-after-1', 'data_hash': seal['data_hash'],
        'lock_hash': file_hash(work / 'lock.json'), 'code_hash': code_hash(),
        'execution_files': files, 'execution_hash': digest(files), 'git_commit': commit,
        'checkout_commit': git('rev-parse', 'HEAD'), 'git_tag': tag,
        'source_note': 'Tag identifies the lab core commit; source/ and execution_files also preserve the added continuation files.',
        'environment': environment(), 'counts': COUNTS, 'models': lock['models'],
        'split_audit_hash': audit_hash,
        'split_audit_resolution_hash': (file_hash(folder(work) / 'split_audit_resolution.json')
                                        if (folder(work) / 'split_audit_resolution.json').exists() else None),
        'historical_files': history_hashes,
        'prompt': messages(splits['train'][0])[0]['content'],
        'prompt_format': 'Pinned tokenizer chat template; Question: <stem>, then A) ... through D); generation prompt enabled.',
        'scorer': 'Highest summed conditional log probability of the A/B/C/D continuation; tie goes to first letter. No free-text parsing.',
        'primary_arm': 'augmented', 'training_config': cfg,
        'learning_rates': RATES, 'selection_seed': 42, 'final_seeds': SEEDS,
        'selection_rule': 'Full 1000 training groups, seed 42, each LR for 2 epochs; compare epoch 1 and 2 on dev. '
                          'Eligible: original accuracy >= base dev original accuracy minus 0.01. '
                          'Maximize joint accuracy, then original accuracy, then prefer fewer epochs, then lower LR. '
                          'No eligible candidate: stop with diagnostics, do not select using test/transfer. '
                          'Use one selected configuration per model for all three final seeds; do not choose the best final seed.',
        'training_definition': 'Each group supplies original plus one rewrite per epoch, alternating rewrites across epochs. '
                               'Answer-letter plus EOS supervision; prompt masked. Existing augmented loss, agreement weight zero.',
        'runtime_training_settings': {'quantization': '4-bit NF4 double quantization',
            'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            'optimizer': 'paged_adamw_8bit', 'warmup_ratio': .05, 'weight_decay': .01,
            'effective_presentations_per_update': cfg['effective_batch'],
            'microbatch': 'Existing GPU memory probe; group pairs per device with matching gradient accumulation',
            'precision': 'bf16 when supported, otherwise fp16', 'gradient_checkpointing': True},
        'metrics': {'original_accuracy': 'Fraction of source questions answered correctly in original wording.',
                    'perturbed_accuracy': 'Mean accuracy over the two rewrites.',
                    'joint_accuracy': 'Fraction correct on original AND both rewrites; denominator is source questions.',
                    'flip_rate': 'Original-correct/rewrite-incorrect pairs divided by twice original-correct questions. '
                                 'Undefined if no originals are correct. Each model/run uses its own eligible denominator.',
                    'answer_change_rate': 'Fraction of original/rewrite pairs with different predicted letters, averaged over both rewrites.'},
        'statistics': {'samples': cfg['bootstrap_samples'], 'seed': 42, 'ci': '95% paired percentile bootstrap over source IDs',
                       'resampling': 'Same IDs for before/after, all views and all seeds; average seed metrics within each draw. '
                                     'Recompute conditional flip denominators for each draw. Report per-seed results, SD and range.',
                       'scope': 'Qwen and Llama separately. Test primary, MMLU transfer secondary. Intervals conditional on trained seeds; no pooled claim.',
                       'original_noninferiority_margin': .01,
                       'outcome_rule': 'Deteriorated if joint delta CI upper < 0 OR original delta CI upper < -0.01; '
                                       'otherwise improved if joint delta CI lower > 0 AND original delta CI lower > -0.01; '
                                       'otherwise inconclusive. No equivalence margin or no-meaningful-change claim.'},
        'amendment': 'The pilot method-selection gate was not met on dev (n=200): consistency tied augmented '
                     'and did not exceed clean joint accuracy. We proceed with plain augmented fine-tuning versus base. '
                     'This is a documented deviation from the original stopping rule; the failed gate remains unchanged. '
                     'The pilot used 400 training questions and one preliminary configuration, not the final before/after experiment.',
        'pilot_metrics': pilot['metrics'],
        'limitations': ['Main rewrites were automatically validated and owner-approved, not independently reviewed item by item.',
                       'One Qwen rewriter; generator/evaluated-model dependence.', 'MMLU transfer contains only 165 questions.',
                       'Results apply to these models, datasets and rewrite pipeline; pretraining exposure is unknown.'],
    }
    immutable(folder(work) / 'protocol.json', protocol)
    (folder(work) / 'PROTOCOL.md').write_text(
        '# Plain augmented fine-tuning versus base\n\n'
        'Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct are evaluated separately. '
        'Train/dev/test/transfer: 1000/200/500/165 source questions, each with original plus two rewrites.\n\n'
        'Prompt: “Answer the multiple-choice question. Respond with only the correct letter (A, B, C, or D).” '
        'Use the pinned chat template and highest conditional A/B/C/D letter score; no text parsing.\n\n'
        f'QLoRA: NF4 double quantization, rank {cfg["rank"]}, alpha {cfg["alpha"]}, dropout {cfg["dropout"]}, '
        f'effective batch {cfg["effective_batch"]} presentations, cap {cfg["max_sequence_cap"]} tokens. '
        'Paged AdamW 8-bit, warmup 0.05, weight decay 0.01. Existing augmented answer loss; no agreement loss.\n\n'
        'Selection: seed 42, all 1000 training groups, learning rates 2e-5/5e-5/1e-4, '
        'checkpoints after 1 and 2 epochs. Original accuracy must be at least base dev accuracy minus 0.01. '
        'Maximize dev joint accuracy, then original accuracy, then prefer fewer epochs and lower LR. '
        'Freeze one configuration per model before test/transfer. Final training seeds: 42/123/2026; report all.\n\n'
        'Metrics: original accuracy, mean rewrite accuracy, all-three-correct joint accuracy, '
        'original-correct to rewrite-incorrect rate, and original/rewrite answer-change rate. '
        'Joint denominator is source questions. Flip denominator is twice the original-correct question count per run.\n\n'
        f'Analysis: {cfg["bootstrap_samples"]} paired source-question bootstrap draws, seed 42, 95% percentile CIs. '
        'Keep views and seeds together, average seed metrics in each draw, recompute flip denominators. '
        'Report per-seed results, mean, SD and range; CIs condition on trained seeds.\n\n'
        + protocol['statistics']['outcome_rule'] + '\n\n'
        + protocol['amendment'] + '\n\n'
        + 'Limitations: ' + ' '.join(protocol['limitations']) + '\n', encoding='utf-8')
    print(f'Protocol frozen; lab commit tagged {tag}. Pilot preserved.', flush=True)


def guard(work):
    lock = guard_source(work)
    splits, seal = frozen(work)
    p = read(folder(work) / 'protocol.json')
    if p['data_hash'] != seal['data_hash'] or p['lock_hash'] != file_hash(Path(work) / 'lock.json'):
        raise ValueError('Before/after data or lock changed')
    if p['execution_files'] != source_files() or p['checkout_commit'] != git('rev-parse', 'HEAD'):
        raise ValueError('Before/after execution source changed')
    if git('rev-list', '-n', '1', p['git_tag']) != p['git_commit']:
        raise ValueError('Lab source tag changed')
    if file_hash(folder(work) / 'split_audit.json') != p['split_audit_hash']:
        raise ValueError('Split audit changed')
    if p['split_audit_resolution_hash'] is not None and (
            file_hash(folder(work) / 'split_audit_resolution.json') != p['split_audit_resolution_hash']):
        raise ValueError('Split audit resolution changed')
    for relative, expected in p['historical_files'].items():
        if file_hash(Path(work) / relative) != expected:
            raise ValueError(f'Historical pilot/run artifact changed: {relative}')
    return lock, splits, p


def evaluation_rows(work, model, records, path, adapter=None):
    """Validate stored predictions, including scores, without running inference."""
    lock = guard_source(work)
    value = read(path)
    expected_identity = {'model': lock['models'][model], 'data_hash': digest(records),
                         'code_hash': code_hash(), 'adapter_hash': adapter_hash(adapter) if adapter else None,
                         'scorer': 'chat-mcq-v1/conditional-ABCD/NF4/explicit-autocast'}
    if not value.get('complete') or value['identity'] != expected_identity:
        raise ValueError(f'Incomplete/mismatched evaluation: {path}')
    expected = {(r['id'], a): r['answer'] for r in records for a in AXES}
    rows = value['results']
    if len(rows) != len(expected) or {(r['id'], r['axis']) for r in rows} != set(expected):
        raise ValueError('Evaluation question/view coverage differs')
    for r in rows:
        scores = r['log_probabilities']
        if set(scores) != set('ABCD') or not all(math.isfinite(v) for v in scores.values()):
            raise ValueError('Missing/nonfinite answer-letter scores')
        chosen = max('ABCD', key=lambda a: scores[a])
        if r['gold'] != expected[r['id'], r['axis']] or r['answer'] != chosen or r['correct'] != (chosen == r['gold']):
            raise ValueError('Prediction, gold label or stored correctness differs from scores/data')
    return rows


def run_evaluation(work, model, records, path, adapter=None):
    evaluate(work, model, records, path, adapter)
    return evaluation_rows(work, model, records, path, adapter)


def baseline(work):
    _, splits, _ = guard(work)
    for model in MODELS:
        path = folder(work) / 'evaluations' / f'dev-{model}-base.json'
        old = Path(work) / 'evaluations' / f'dev-{model}-base.json'
        if not path.exists() and old.exists() and read(old).get('complete'):
            evaluation_rows(work, model, splits['dev'], old)
            copy_unchanged(old, path)
        rows = run_evaluation(work, model, splits['dev'], path)
        immutable(folder(work) / f'dev-{model}-base-metrics.json', describe(rows))
        print(model, 'base dev:', describe(rows), flush=True)


def diagnostics(base, after, manifest):
    b = {(r['id'], r['axis']): r for r in base}
    changes = sum(r['answer'] != b[r['id'], r['axis']]['answer'] for r in after)
    score_change = sum(abs(r['log_probabilities'][a] - b[r['id'], r['axis']]['log_probabilities'][a])
                       for r in after for a in 'ABCD') / (4 * len(after))
    return {'answer_change_vs_base': changes / len(after), 'mean_absolute_letter_log_score_change': score_change,
            'training_diagnostic_ce': manifest.get('diagnostic_ce'),
            'training_loss_history': [v for v in manifest.get('log_history', []) if 'loss' in v or 'train_loss' in v]}


def choose(candidates, floor):
    eligible = [c for c in candidates if c['metrics']['original_accuracy'] >= floor]
    if not eligible:
        raise ValueError('No configuration meets the dev original-accuracy guardrail; inspect saved tuning diagnostics')
    return max(eligible, key=lambda c: (c['metrics']['joint_accuracy'], c['metrics']['original_accuracy'],
                                       -c['epochs'], -c['lr']))


def tune(work):
    _, splits, protocol = guard(work)
    if (folder(work) / 'final_config.json').exists():
        raise ValueError('Final configuration frozen; tuning is closed')
    for model in MODELS:
        base = evaluation_rows(work, model, splits['dev'], folder(work) / 'evaluations' / f'dev-{model}-base.json')
        floor = describe(base)['original_accuracy'] - protocol['statistics']['original_noninferiority_margin']
        candidates = []
        for lr in protocol['learning_rates']:
            run_id = f'{PREFIX}-tune-{model}-{lr:g}'
            run = train(work, model, 'augmented', protocol['selection_seed'], lr, 0, run_id, epochs=2)
            manifest = read(run / 'manifest.json')
            if manifest['status'] != 'complete' or not manifest['reload_parity']:
                raise ValueError('Tuning run incomplete or failed reload parity')
            checkpoints = sorted((run / 'checkpoints').glob('checkpoint-*'))
            seen_epochs = set()
            for cp in checkpoints:
                epoch = read(cp / 'trainer_state.json')['epoch']
                if abs(epoch - round(epoch)) > 1e-6 or round(epoch) not in (1, 2):
                    continue
                epoch = round(epoch)
                if epoch in seen_epochs:
                    raise ValueError('Duplicate epoch checkpoint')
                seen_epochs.add(epoch)
                path = folder(work) / 'evaluations' / f'{run_id}-{cp.name}-dev.json'
                rows = run_evaluation(work, model, splits['dev'], path, cp)
                candidate = {'lr': lr, 'epochs': epoch, 'seed': protocol['selection_seed'], 'arm': 'augmented',
                             'checkpoint': cp.relative_to(work).as_posix(), 'checkpoint_hash': adapter_hash(cp),
                             'manifest': (run / 'manifest.json').relative_to(work).as_posix(),
                             'manifest_hash': file_hash(run / 'manifest.json'),
                             'evaluation': path.relative_to(work).as_posix(), 'evaluation_hash': file_hash(path),
                             'metrics': describe(rows), 'diagnostics': diagnostics(base, rows, manifest)}
                candidates.append(candidate)
                print(model, lr, 'epoch', epoch, candidate['metrics'], candidate['diagnostics']['answer_change_vs_base'], flush=True)
            if seen_epochs != {1, 2}:
                raise ValueError('Expected checkpoints after both full epochs')
            write(folder(work) / f'tuning-{model}.json', {'candidates': candidates, 'original_floor': floor})
        selected = choose(candidates, floor)
        immutable(folder(work) / f'selection-{model}.json', {'selected': selected, 'original_floor': floor,
                  'protocol_hash': file_hash(folder(work) / 'protocol.json'), 'candidates': candidates})


def seal(work):
    _, _, protocol = guard(work)
    selections = {}
    for model in MODELS:
        selection = read(folder(work) / f'selection-{model}.json')
        if selection['protocol_hash'] != file_hash(folder(work) / 'protocol.json'):
            raise ValueError('Selection protocol differs')
        for candidate in selection['candidates']:
            for key in ('manifest', 'evaluation'):
                if file_hash(Path(work) / candidate[key]) != candidate[key + '_hash']:
                    raise ValueError('Tuning artifact changed')
            if adapter_hash(Path(work) / candidate['checkpoint']) != candidate['checkpoint_hash']:
                raise ValueError('Tuning checkpoint changed')
        if selection['selected'] != choose(selection['candidates'], selection['original_floor']):
            raise ValueError('Selected configuration violates recorded selection rule')
        selections[model] = {'lr': selection['selected']['lr'], 'epochs': selection['selected']['epochs'],
                             'selection_hash': file_hash(folder(work) / f'selection-{model}.json')}
    immutable(folder(work) / 'final_config.json', {'protocol_hash': file_hash(folder(work) / 'protocol.json'),
              'selections': selections, 'seeds': protocol['final_seeds'], 'arm': protocol['primary_arm']})
    print('Final configurations frozen. Test/transfer evaluation is now eligible after training.', flush=True)


def final_config(work):
    lock, splits, protocol = guard(work)
    value = read(folder(work) / 'final_config.json')
    if value['protocol_hash'] != file_hash(folder(work) / 'protocol.json') or value['seeds'] != SEEDS or value['arm'] != 'augmented':
        raise ValueError('Final configuration differs from protocol')
    for model in MODELS:
        if value['selections'][model]['selection_hash'] != file_hash(folder(work) / f'selection-{model}.json'):
            raise ValueError('Final selection changed')
        selected = read(folder(work) / f'selection-{model}.json')['selected']
        if any(value['selections'][model][k] != selected[k] for k in ('lr', 'epochs')):
            raise ValueError('Final settings differ from selected configuration')
    return lock, splits, protocol, value


def final_run(work, model, seed):
    return Path(work) / 'runs' / f'{PREFIX}-final-{model}-{seed}'


def train_final(work):
    _, _, _, config = final_config(work)
    for model in MODELS:
        settings = config['selections'][model]
        for seed in config['seeds']:
            train(work, model, 'augmented', seed, settings['lr'], 0, final_run(work, model, seed).name,
                  epochs=settings['epochs'])


def verify_final_runs(work, config):
    splits, data_seal = frozen(work)
    for model in MODELS:
        for seed in config['seeds']:
            run = final_run(work, model, seed)
            manifest = read(run / 'manifest.json')
            settings = config['selections'][model]
            identity = {'model': model, 'arm': 'augmented', 'seed': seed, 'lr': settings['lr'],
                        'lambda': 0, 'epochs': settings['epochs'], 'size': len(splits['train']),
                        'max_steps': -1, 'data_hash': data_seal['data_hash'], 'code_hash': code_hash(),
                        'train_ids_hash': digest([r['id'] for r in splits['train']])}
            if any(manifest['identity'].get(k) != v for k, v in identity.items()):
                raise ValueError('Final training run uses different settings')
            if (manifest['status'] != 'complete' or not manifest['reload_parity'] or
                    manifest['adapter_hash'] != adapter_hash(run / 'adapter')):
                raise ValueError('Final training run incomplete or adapter changed')


def evaluate_final(work):
    _, splits, _, config = final_config(work)
    verify_final_runs(work, config)
    for model in MODELS:
        for role in ('test', 'transfer'):
            path = folder(work) / 'evaluations' / f'final-{model}-base-{role}.json'
            run_evaluation(work, model, splits[role], path)
            for seed in config['seeds']:
                path = folder(work) / 'evaluations' / f'final-{model}-augmented-{seed}-{role}.json'
                run_evaluation(work, model, splits[role], path, final_run(work, model, seed) / 'adapter')


def report(work):
    _, splits, protocol, config = final_config(work)
    verify_final_runs(work, config)
    comparisons = []
    for model in MODELS:
        for role in ('test', 'transfer'):
            base = evaluation_rows(work, model, splits[role], folder(work) / 'evaluations' / f'final-{model}-base-{role}.json')
            after = [evaluation_rows(work, model, splits[role],
                     folder(work) / 'evaluations' / f'final-{model}-augmented-{seed}-{role}.json',
                     final_run(work, model, seed) / 'adapter') for seed in config['seeds']]
            comparisons.append({'model': model, 'split': role,
                **compare(base, after, config['seeds'], samples=protocol['statistics']['samples'],
                          margin=protocol['statistics']['original_noninferiority_margin']),
                'detailed_before': summarize(base),
                'detailed_after': {str(seed): summarize(rows) for seed, rows in zip(config['seeds'], after)}})
    out = folder(work) / 'reports'
    immutable(out / 'statistics.json', {'protocol_hash': file_hash(folder(work) / 'protocol.json'),
              'final_config_hash': file_hash(folder(work) / 'final_config.json'), 'comparisons': comparisons})

    def percent(value):
        return 'undefined' if value is None else f'{100 * value:.2f}'

    def interval(value):
        return 'undefined' if value is None else f'[{percent(value[0])}, {percent(value[1])}]'

    lines = ['# Before/after results', '', 'After = plain augmented fine-tuning. Rates are percentages; differences and SD are percentage points.', '']
    table = []
    for role, heading in (('test', 'Primary test'), ('transfer', 'MMLU transfer (secondary)')):
        lines += [f'## {heading}', '', '| Model | Metric | Before | After mean | Difference | 95% CI | Seed SD | Seed range |',
                  '|---|---|---:|---:|---:|---|---:|---|']
        for c in (v for v in comparisons if v['split'] == role):
            for metric, m in c['metrics'].items():
                lines.append(f'| {c["model"]} | {metric} | {percent(m["before"])} | {percent(m["after_mean"])} | '
                             f'{percent(m["delta"])} | {interval(m["ci95"])} | {percent(m["after_seed_sd"])} | '
                             f'{percent(m["after_seed_min"])}–{percent(m["after_seed_max"])} |')
                for s in m['per_seed']:
                    table.append({'model': c['model'], 'split': role, 'metric': metric, 'seed': s['seed'],
                                  'before': m['before'], 'after': s['after'], 'delta': s['delta'],
                                  'ci95_low': s['ci95'][0] if s['ci95'] else None,
                                  'ci95_high': s['ci95'][1] if s['ci95'] else None})
        for c in (v for v in comparisons if v['split'] == role):
            lines += ['', f'{c["model"]}: **{c["outcome"]}**, {c["n"]} source questions; '
                      f'{c["presentations_per_model_run"]} presentations per model run.', '']
    lines += ['## Per-seed results', '', '| Model | Split | Seed | Metric | After | Difference | 95% CI |', '|---|---|---:|---|---:|---:|---|']
    for r in table:
        ci = [r['ci95_low'], r['ci95_high']] if r['ci95_low'] is not None else None
        lines.append(f'| {r["model"]} | {r["split"]} | {r["seed"]} | {r["metric"]} | {percent(r["after"])} | {percent(r["delta"])} | {interval(ci)} |')
    lines += ['', '## Interpretation', '', protocol['statistics']['outcome_rule'], '', comparisons[0]['uncertainty'],
              '', '## Pilot amendment', '', protocol['amendment'], '',
              'The unchanged pilot decision, selections and pre-existing run manifests are preserved in ../appendix/.', '',
              '## Limitations', '', *['- ' + item for item in protocol['limitations']], '']
    (out / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    with (out / 'per_seed.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('Reports:', out / 'RESULTS.md', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('stage', choices=('setup', 'baseline', 'tune', 'seal', 'train', 'evaluate', 'report', 'all'))
    args = parser.parse_args()
    actions = {'setup': setup, 'baseline': baseline, 'tune': tune, 'seal': seal,
               'train': train_final, 'evaluate': evaluate_final, 'report': report}
    if args.stage != 'all':
        actions[args.stage](args.work)
        return
    setup(args.work)
    if not (folder(args.work) / 'final_config.json').exists():
        for stage in ('baseline', 'tune', 'seal'):
            print('Stage:', stage, flush=True)
            actions[stage](args.work)
    for stage in ('train', 'evaluate', 'report'):
        print('Stage:', stage, flush=True)
        actions[stage](args.work)


if __name__ == '__main__':
    main()
