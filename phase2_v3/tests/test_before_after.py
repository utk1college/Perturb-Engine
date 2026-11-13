"""CPU checks for the continuation, paired analysis and preserved pilot artifacts."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from phase2.common import ROOT, adapter_hash, digest, file_hash, read, record_id, write
from phase2_v3.common import PARTITIONS, code_hash
from phase2_v3.lab import before_after as workflow
from phase2_v3.lab import before_after_metrics as metrics


def record(text):
    return {'id': record_id(text), 'question': text, 'choices': ['one', 'two', 'three', 'four'],
            'answer': 'A', 'subject': 'fixture', 'variants': {
                'perturbation_1': {'text': text + ' rewritten alpha', 'family': 'lexical'},
                'perturbation_2': {'text': text + ' rewritten beta', 'family': 'syntactic'}}}


def predictions(records, answers):
    result = []
    for r, choices in zip(records, answers):
        for axis, answer in zip(metrics.AXES, choices):
            result.append({'id': r['id'], 'axis': axis, 'answer': answer, 'gold': 'A', 'correct': answer == 'A',
                           'log_probabilities': {a: -.1 if a == answer else -4. for a in 'ABCD'},
                           'subject': r['subject'], 'family': 'original' if axis == 'original' else r['variants'][axis]['family']})
    return result


class StatisticsTests(unittest.TestCase):
    def test_joint_denominator_and_conditional_flip_denominator(self):
        records = [record('first'), record('second')]
        rows = predictions(records, [('A', 'A', 'B'), ('B', 'A', 'A')])
        result = metrics.describe(rows)
        self.assertEqual(result, {'original_accuracy': .5, 'perturbed_accuracy': .75,
                                 'joint_accuracy': 0., 'flip_rate': .5, 'answer_change_rate': .75})

    def test_paired_bootstrap_retains_questions_views_and_seeds(self):
        records = [record(str(i)) for i in range(5)]
        base = predictions(records, [('A', 'B', 'A')] * 5)
        after = [predictions(records, [('A', 'A', 'A')] * 5),
                 predictions(records, [('A', 'B', 'A')] * 5),
                 predictions(records, [('A', 'A', 'A')] * 5)]
        result = metrics.compare(base, after, [42, 123, 2026], samples=200)
        self.assertEqual(result['n'], 5)
        self.assertEqual(result['presentations_per_model_run'], 15)
        self.assertAlmostEqual(result['metrics']['joint_accuracy']['delta'], 2 / 3)
        np.testing.assert_allclose(result['metrics']['joint_accuracy']['ci95'], [2 / 3, 2 / 3])
        self.assertGreater(result['metrics']['joint_accuracy']['after_seed_sd'], .5)
        self.assertEqual(result['outcome'], 'improved')
        same = metrics.compare(base, [base, base, base], [42, 123, 2026], samples=50)
        self.assertEqual(same['outcome'], 'inconclusive')
        self.assertEqual(same['metrics']['joint_accuracy']['ci95'], [0., 0.])

    def test_bootstrap_ratios_recomputed_per_resample(self):
        records = [record(str(i)) for i in range(3)]
        base = predictions(records, [('A', 'A', 'B'), ('A', 'A', 'A'), ('A', 'B', 'B')])
        aft = predictions(records, [('A', 'A', 'A'), ('B', 'A', 'A'), ('A', 'A', 'B')])
        result = metrics.compare(base, [aft] * 3, [42, 123, 2026], samples=100)
        # Some draws sample only question 2, whose after-original is wrong;
        # its conditional flip denominator is zero, so CI must be undefined.
        self.assertAlmostEqual(result['metrics']['flip_rate']['delta'], -.25)
        self.assertIsNone(result['metrics']['flip_rate']['ci95'])
        self.assertLess(result['metrics']['flip_rate']['valid_bootstrap_draws'], 100)

    def test_outcomes_and_mismatched_pairs(self):
        self.assertEqual(metrics.classify([-.04, -.001], [0, .01], .01), 'deteriorated')
        self.assertEqual(metrics.classify([.01, .04], [-.03, -.02], .01), 'deteriorated')
        self.assertEqual(metrics.classify([.01, .04], [-.02, .01], .01), 'inconclusive')
        self.assertEqual(metrics.classify([0, .04], [0, .01], .01), 'inconclusive')
        a = predictions([record('a')], [('A', 'A', 'A')])
        b = predictions([record('b')], [('A', 'A', 'A')])
        with self.assertRaisesRegex(ValueError, 'IDs differ'):
            metrics.compare(a, [b] * 3, [42, 123, 2026], samples=10)


class IntegrityTests(unittest.TestCase):
    def test_cross_split_rewrite_duplicate_is_found(self):
        a, b = record('Which animals migrate north?'), record('What substance conducts electricity?')
        b['variants']['perturbation_1']['text'] = a['question']
        result = workflow.split_audit({'train': [a], 'dev': [b]}, np.eye(6), .98)
        self.assertTrue(any(v['left']['axis'] == 'original' and v['right']['axis'] == 'perturbation_1'
                            for v in result['near_duplicate_candidates']))

    def test_semantic_cross_split_duplicate_is_found(self):
        a, b = record('Owl feather wing nocturnal'), record('Copper wire current conductor')
        vectors = np.eye(6)
        vectors[3] = vectors[0]
        result = workflow.split_audit({'train': [a], 'test': [b]}, vectors, .98)
        self.assertTrue(any('embedding_neighbor' in v['checks'] for v in result['near_duplicate_candidates']))

    def test_selection_ties_and_guardrail(self):
        def candidate(lr, epoch, joint=.8, original=.9):
            return {'lr': lr, 'epochs': epoch, 'metrics': {'joint_accuracy': joint, 'original_accuracy': original}}
        values = [candidate(1e-4, 1), candidate(2e-5, 2), candidate(2e-5, 1), candidate(5e-5, 1, .95, .7)]
        self.assertEqual(workflow.choose(values, .89), values[2])
        with self.assertRaises(ValueError):
            workflow.choose(values, .99)

    def test_reviewed_chromosome_pair_keeps_original_audit(self):
        sperm = record('How many chromosomes does a human sperm cell contain?')
        zygote = record('How many chromosomes does a human zygote contain?')
        sperm['id'] = '39196c962010b0aaa3f0cf2159ade5540cbac92711af9e26d6c10724f3d3dbdd'
        zygote['id'] = '6b1360e439c95be58d4cb504eb0cdae42bed3ab2a08b0f1b0750e62ea18fda83'
        sperm['choices'] = ['22', '23 chromosomes', '44', '46']
        sperm['answer'] = 'B'
        zygote['choices'] = ['22', '23', '44', '46 chromosomes']
        zygote['answer'] = 'D'
        sperm['variants']['perturbation_1']['text'] = 'How many chromosomes are present in a human sperm cell?'
        zygote['variants']['perturbation_2']['text'] = 'How many chromosomes are present in a human zygote?'
        splits = {'qualification': [sperm], 'dev': [zygote]}
        result = {'near_duplicate_candidates': [{'left': {'role': 'qualification', 'id': sperm['id'],
                  'axis': 'perturbation_1', 'text': sperm['variants']['perturbation_1']['text']},
                  'right': {'role': 'dev', 'id': zygote['id'], 'axis': 'perturbation_2',
                            'text': zygote['variants']['perturbation_2']['text']},
                  'checks': ['exact_token_bag_or_bounded_fuzzy']}]}
        self.assertTrue(workflow.is_reviewed_nonduplicate(result, splits))
        changed = dict(result)
        changed['near_duplicate_candidates'] = result['near_duplicate_candidates'] * 2
        self.assertFalse(workflow.is_reviewed_nonduplicate(changed, splits))
        with tempfile.TemporaryDirectory(dir=ROOT / 'phase2_work') as temp:
            work = Path(temp)
            lock = {'sbert': {'repo': 'fixture', 'revision': 'fixture'},
                    'config': {'semantic_duplicate_threshold': .98}}
            path = workflow.folder(work) / 'split_audit.json'
            write(path, {'identity': {'data_hash': digest(splits), 'encoder': lock['sbert'],
                                      'threshold': .98, 'implementation': 'original audited source hash'}, **result})
            previous_hash = file_hash(path)
            self.assertEqual(workflow.audit(work, splits, lock), previous_hash)
            resolution = read(workflow.folder(work) / 'split_audit_resolution.json')
            self.assertEqual(resolution['audit_hash'], previous_hash)
            self.assertEqual(resolution['decision'], 'distinct_questions')
            self.assertEqual(file_hash(path), previous_hash)
            self.assertEqual(workflow.audit(work, splits, lock), previous_hash)


class WorkflowTests(unittest.TestCase):
    def test_full_order_freezing_reuse_and_preservation(self):
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            cfg = read(ROOT / 'phase2_v3/config.json')
            cfg['bootstrap_samples'] = 30
            specs = {k: {'repo': v, 'revision': 'fixture'} for k, v in cfg['models'].items()}
            lock = {'config': cfg, 'config_hash': digest(cfg), 'implementation_hash': code_hash(),
                    'models': specs, 'sbert': {'repo': 'fixture', 'revision': 'fixture'}}
            write(work / 'lock.json', lock)
            splits = {s: [record(f'{s} source question {i}') for i in range(3)] for s in PARTITIONS}
            for s, records in splits.items():
                write(work / 'data' / f'{s}.json', records)
            write(work / 'data/seal.json', {'data_hash': digest(splits), 'lock_hash': file_hash(work / 'lock.json'),
                                           'inputs': {}, 'counts': {s: 3 for s in PARTITIONS}})
            pilot = {'accepted': False, 'data_hash': digest(splits), 'code_hash': code_hash(),
                     'metrics': {'fixture': 'Preserve the failed pilot'}}
            write(work / 'pilot_gate.json', pilot)
            write(work / 'selections/pilot-qwen.json', {'arms': {'augmented': {'selected': {
                'checkpoint': 'runs/pilot-qwen-augmented/checkpoints/checkpoint-100'}}}})
            write(work / 'runs/pilot-qwen-augmented/manifest.json', {'git_sha': 'a' * 40, 'status': 'complete'})
            write(work / 'runs/old-incomplete/manifest.json', {'status': 'running', 'fixture': True})
            original_files = {str(p): file_hash(p) for p in work.rglob('*') if p.is_file()}
            trained, evaluated, tags = [], [], []

            def fake_git(*args):
                if args[0] == 'ls-files':
                    return '\n'.join(workflow.source_files())
                if args[0] in ('rev-parse', 'rev-list'):
                    return 'a' * 40
                if args[0] == 'tag' and args[1] != '--list':
                    tags.append(args[1])
                return ''

            def fake_audit(work, data, pinned):
                p = workflow.folder(work) / 'split_audit.json'
                write(p, {'fixture': True, 'near_duplicate_candidates': []})
                return file_hash(p)

            def fake_train(work, model, arm, seed, lr, weight, run_id, size=None, max_steps=-1, epochs=None):
                self.assertEqual(arm, 'augmented')
                self.assertEqual(weight, 0)
                self.assertIsNone(size)
                if '-final-' in run_id:
                    self.assertTrue((workflow.folder(work) / 'final_config.json').exists())
                run = Path(work) / 'runs' / run_id
                trained.append((model, seed, lr, epochs, run_id))
                for name, epoch in [('adapter', epochs)] + [(f'checkpoints/checkpoint-{e}', e) for e in range(1, epochs + 1)]:
                    p = run / name
                    write(p / 'adapter_config.json', {'fixture': True})
                    write(p / 'trainer_state.json', {'epoch': epoch})
                    (p / 'adapter_model.safetensors').write_bytes(b'synthetic weights, never a real model')
                identity = {'model': model, 'arm': arm, 'seed': seed, 'lr': lr, 'lambda': weight, 'epochs': epochs,
                            'size': len(splits['train']), 'data_hash': digest(splits), 'code_hash': code_hash(),
                            'max_steps': -1, 'train_ids_hash': digest([r['id'] for r in splits['train']])}
                write(run / 'manifest.json', {'identity': identity, 'status': 'complete', 'reload_parity': True,
                                             'adapter_hash': adapter_hash(run / 'adapter'), 'diagnostic_ce': {'before': 1., 'after': .1}})
                return run

            def fake_evaluate(work, model, records, path, adapter=None):
                if path.exists():
                    return read(path)['results']
                if 'final-' in path.name:
                    self.assertTrue((workflow.folder(work) / 'final_config.json').exists())
                    self.assertEqual(len([x for x in trained if '-final-' in x[-1]]), 6)
                evaluated.append(path.name)
                rows = predictions(records, [('A', 'A', 'A') if adapter else ('A', 'B', 'A')] * len(records))
                write(path, {'complete': True, 'identity': {'model': specs[model], 'data_hash': digest(records),
                      'code_hash': code_hash(), 'adapter_hash': adapter_hash(adapter) if adapter else None,
                      'scorer': 'chat-mcq-v1/conditional-ABCD/NF4/explicit-autocast'}, 'results': rows})
                return rows

            old_base = work / 'evaluations/dev-qwen-base.json'
            fake_evaluate(work, 'qwen', splits['dev'], old_base)
            original_files[str(old_base)] = file_hash(old_base)
            old_partial_base = work / 'evaluations/dev-llama-base.json'
            write(old_partial_base, {'complete': False, 'results': [], 'fixture': 'Preserve old partial evaluation'})
            original_files[str(old_partial_base)] = file_hash(old_partial_base)
            evaluated.clear()
            with patch.object(workflow, 'COUNTS', {s: 3 for s in PARTITIONS}), \
                 patch.object(workflow, 'git', side_effect=fake_git), \
                 patch.object(workflow, 'audit', side_effect=fake_audit), \
                 patch.object(workflow, 'environment', return_value={'fixture': True}), \
                 patch.object(workflow, 'train', side_effect=fake_train), \
                 patch.object(workflow, 'evaluate', side_effect=fake_evaluate):
                workflow.setup(work)
                with self.assertRaises(FileNotFoundError):
                    workflow.evaluate_final(work)
                workflow.baseline(work)
                self.assertNotIn('dev-qwen-base.json', evaluated)
                workflow.tune(work)
                self.assertEqual(len(trained), 6)
                self.assertTrue(all(seed == 42 for _, seed, *_ in trained))
                workflow.seal(work)
                config = read(workflow.folder(work) / 'final_config.json')
                self.assertTrue(all(v['lr'] == 2e-5 and v['epochs'] == 1 for v in config['selections'].values()))
                with self.assertRaisesRegex(ValueError, 'tuning is closed'):
                    workflow.tune(work)
                workflow.train_final(work)
                self.assertEqual([v[1] for v in trained[6:]], [42, 123, 2026] * 2)
                workflow.evaluate_final(work)
                workflow.report(work)
                result = read(workflow.folder(work) / 'reports/statistics.json')
                self.assertEqual(len(result['comparisons']), 4)
                self.assertTrue(all(c['n'] == 3 for c in result['comparisons']))
                self.assertTrue((workflow.folder(work) / 'reports/RESULTS.md').exists())
                workflow.setup(work)  # existing protocol is verified, not rewritten
                with patch.object(workflow, 'baseline', side_effect=AssertionError('Must not revisit dev')), \
                     patch.object(workflow, 'tune', side_effect=AssertionError('Must not retune')), \
                     patch.object(workflow, 'train_final') as resumed_train, \
                     patch.object(workflow, 'evaluate_final') as resumed_eval, \
                     patch.object(workflow, 'report') as resumed_report, \
                     patch('sys.argv', ['before_after', '--work', str(work), 'all']):
                    workflow.main()
                    resumed_train.assert_called_once()
                    resumed_eval.assert_called_once()
                    resumed_report.assert_called_once()
                original_final = read(workflow.folder(work) / 'final_config.json')
                changed_final = read(workflow.folder(work) / 'final_config.json')
                changed_final['selections']['qwen']['lr'] = 1e-4
                write(workflow.folder(work) / 'final_config.json', changed_final)
                with self.assertRaisesRegex(ValueError, 'differ from selected'):
                    workflow.final_config(work)
                write(workflow.folder(work) / 'final_config.json', original_final)
                # Stored answer must agree with the saved A/B/C/D scores.
                path = workflow.folder(work) / 'evaluations/dev-qwen-base.json'
                payload = read(path)
                payload['results'][0]['log_probabilities']['B'] = 1.
                write(path, payload)
                with self.assertRaisesRegex(ValueError, 'Prediction'):
                    workflow.evaluation_rows(work, 'qwen', splits['dev'], path)
            self.assertEqual(len(tags), 1)
            self.assertEqual(read(work / 'pilot_gate.json'), pilot)
            for p, h in original_files.items():
                self.assertEqual(file_hash(p), h, p)


if __name__ == '__main__':
    unittest.main()
