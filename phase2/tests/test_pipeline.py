import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from phase2.common import ROOT, assert_disjoint, digest, messages, parse_answer, record_id, write, read, frozen_data
from phase2.data import DuplicateIndex, safe_change, source_row
from phase2.learning import encode_example, training_rows
from phase2.metrics import holm, paired, summarize


def record(text='What is a cell?'):
    return {'id': record_id(text), 'question': text, 'choices': ['A cell', 'A star', 'A rock', 'A city'],
            'answer': 'A', 'subject': 'biology', 'variants': {'syntactic': {'text': 'A cell is what?', 'family': 'voice'}}}


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 2
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [10, 11, 12, 13]
    def encode(self, text, add_special_tokens=False):
        return [20 + 'ABCD'.index(text)]


def results(predictions):
    rows = []
    for i, (original, syntactic) in enumerate(predictions):
        for axis, answer in [('original', original), ('syntactic', syntactic)]:
            rows.append({'id': str(i), 'axis': axis, 'answer': answer, 'gold': 'A', 'correct': answer == 'A',
                         'subject': 'fixture', 'family': 'fixture'})
    return rows


class PipelineTests(unittest.TestCase):
    def test_group_integrity(self):
        r = record()
        with self.assertRaises(ValueError):
            assert_disjoint({'train': [r], 'test': [r]})
        assert_disjoint({'train': [r], 'test': [record('What is a star?')]})

    def test_duplicates(self):
        index = DuplicateIndex()
        index.add('What is the capital of France?', 'x')
        self.assertEqual(index.find('WHAT is the capital of France?'), 'x')
        self.assertEqual(index.find('What is the capital of France ?'), 'x')
        self.assertIsNone(index.find('Photosynthesis converts sunlight to energy.'))

    def test_fuzzy_lookup_does_not_scan_common_postings(self):
        index = DuplicateIndex()
        for i in range(10000):
            index.add(f'Explain cellular biology mechanism unique_{i}', str(i))
        self.assertIsNone(index.find('Explain cellular biology mechanism unseen_topic'))
        self.assertEqual(index.stats['candidate_checks'], 0)
        self.assertEqual(index.find('Explain cellular biology mechanism unique_9999'), '9999')

    def test_prepare_resumes_after_committed_cursor(self):
        from phase2.data import scan_sources
        import sqlite3
        scratch = ROOT / 'phase2_artifacts'
        scratch.mkdir(exist_ok=True)
        rows = [{'question': f'specimen_{i} trait_{i} organ_{i} mutation_{i}?',
                 'choices': ['A', 'B', 'C', 'D'], 'answer': i % 4} for i in range(1000)]
        class Interrupted:
            calls = 0
            def __len__(self):
                return len(rows)
            def __getitem__(self, i):
                self.calls += 1
                if self.calls == 501:
                    raise KeyboardInterrupt('Simulated interruption')
                return rows[i]
        lock = {'config': {'seed': 42, 'subjects': []}, 'sources': [
            {'repo': 'fixture', 'config': 'fixture', 'split': 'train', 'role': 'train', 'revision': 'fixture'}]}
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            with self.assertRaises(KeyboardInterrupt):
                scan_sources(work, lock, lambda *a, **k: Interrupted())
            from contextlib import closing
            with closing(sqlite3.connect(work / 'data/prepare.sqlite3')) as db:
                self.assertEqual(db.execute("SELECT value FROM meta WHERE key='cursor:0'").fetchone()[0], '500')
            pools, exclusions, stats = scan_sources(work, lock, lambda *a, **k: rows)
            self.assertEqual(len(pools['train']), 1000)
            self.assertEqual(len({r['id'] for r in pools['train']}), 1000)
            self.assertEqual(exclusions, [])
            changed = {**lock, 'config': {**lock['config'], 'seed': 7}}
            with self.assertRaises(ValueError):
                scan_sources(work, changed, lambda *a, **k: rows)

    def test_safety(self):
        self.assertFalse(safe_change('There are 10 cells.', 'There are 20 cells.'))
        self.assertFalse(safe_change('It is not a cell.', 'It is a cell.'))
        self.assertFalse(safe_change('A cell.', 'A cell.'))
        self.assertTrue(safe_change('The scientist examined the cell.', 'The cell was examined by the scientist.'))

    def test_source(self):
        r = source_row({'question': 'What?', 'choices': ['x', 'y', 'z', 'w'], 'answer': 2},
                       {'repo': 'cais/mmlu', 'config': 'auxiliary_train', 'role': 'train'}, 9)
        self.assertEqual(r['answer'], 'C')

    def test_prompt_parity_and_masks(self):
        r, tok = record(), Tokenizer()
        self.assertEqual(messages(r)[1]['content'].count('A)'), 1)
        encoded = encode_example(tok, r, 'original', 100)
        self.assertEqual(encoded['labels'], [-100, -100, -100, -100, 20, 2])
        clean, ex1 = training_rows(tok, [r], 'clean', 100)
        aug, ex2 = training_rows(tok, [r], 'augmented', 100)
        self.assertEqual(len(clean), len(aug))
        self.assertEqual(ex1, ex2)
        with self.assertRaises(ValueError):
            encode_example(tok, r, 'original', 4)

    def test_parser(self):
        self.assertEqual(parse_answer(' B.\n'), 'B')
        for text in ['The answer is A', 'A or B', 'ERROR: A', 'a', '']:
            self.assertEqual(parse_answer(text), 'INVALID')

    def test_metrics(self):
        r = results([('A', 'A'), ('A', 'B'), ('B', 'A'), ('B', 'B')])
        metrics = summarize(r)
        self.assertEqual(metrics['axes']['syntactic']['joint_accuracy'], 0.25)
        self.assertEqual(metrics['axes']['syntactic']['flip_rate'], 0.5)
        better = results([('A', 'A')] * 4)
        stat = paired(r, better, samples=200)
        self.assertEqual(stat['delta'], 0.75)
        self.assertEqual(stat['n'], 4)
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        with self.assertRaises(ValueError):
            paired(r, better[:-1])

    def test_atomic_json(self):
        scratch = ROOT / 'phase2_artifacts'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            path = Path(folder) / 'test.json'
            write(path, {'x': 'é'})
            self.assertEqual(read(path), {'x': 'é'})
            self.assertEqual(len(list(Path(folder).iterdir())), 1)

    def test_exact_scoring(self):
        import torch
        from types import SimpleNamespace
        from phase2.learning import score_continuations, AnswerCollator
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.config = SimpleNamespace(max_position_embeddings=100)
            def forward(self, input_ids, attention_mask, use_cache):
                # Uniform logits: probability of a k-token continuation is (1/32)^k.
                return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 32))
        scores = score_continuations(Model(), [[10, 11, 20], [10, 11, 20, 21]], [2, 2], 2)
        self.assertAlmostEqual(scores[0], -__import__('math').log(32), places=5)
        self.assertAlmostEqual(scores[1], -2*__import__('math').log(32), places=5)
        collated = AnswerCollator(2)([{'input_ids': [10, 20], 'attention_mask': [1, 1], 'labels': [-100, 20]},
                                    {'input_ids': [10, 11, 21], 'attention_mask': [1, 1, 1], 'labels': [-100, -100, 21]}])
        self.assertTrue((collated['labels'][0, 2:] == -100).all())
        self.assertTrue((collated['attention_mask'][0, 2:] == 0).all())

    def test_freeze_requires_real_review_and_detects_edits(self):
        import csv
        from phase2.data import export_review, freeze
        scratch = ROOT / 'phase2_artifacts'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            config = read(ROOT / 'phase2/config.json')
            config['minimum_sizes'] = {s: 1 for s in ('train', 'dev', 'test')}
            write(work / 'lock.json', {'config': config})
            for split in ('train', 'dev', 'test'):
                r = record('Question in ' + split + '?')
                write(work / 'data' / (split + '.draft.json'), {'records': [r]})
            export_review(work)
            with self.assertRaises(ValueError):
                freeze(work)
            review = work / 'data/review.csv'
            with review.open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                r['decision'] = 'accept'
                r['reviewer'] = 'UNIT TEST FIXTURE (not experimental data)'
            with review.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            freeze(work)
            frozen_data(work)
            review.write_text('changed', encoding='utf-8')
            with self.assertRaises(ValueError):
                frozen_data(work)

    def test_report_produces_paper_artifacts(self):
        from phase2.common import file_hash
        from phase2.metrics import report
        scratch = ROOT / 'phase2_artifacts'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            splits = {s: [record('Question in ' + s + '?')] for s in ('train', 'dev', 'test')}
            write(work / 'lock.json', {'fixture': True})
            review = work / 'data/review.csv'
            review.parent.mkdir(parents=True)
            review.write_text('UNIT TEST FIXTURE', encoding='utf-8')
            for split, rs in splits.items():
                write(work / 'data' / (split + '.json'), rs)
            write(work / 'data/seal.json', {'data_hash': digest(splits),
                'lock_hash': file_hash(work / 'lock.json'), 'review_hash': file_hash(review)})
            write(work / 'final_protocol.json', {'models': ['qwen'], 'seeds': [42, 123],
                'data_hash': digest(splits), 'bootstrap_samples': 200, 'clean_accuracy_margin': 0.01})
            for arm in ('base', 'clean', 'augmented'):
                for seed in ([0] if arm == 'base' else [42, 123]):
                    name = 'final-qwen-base' if arm == 'base' else f'final-qwen-{arm}-{seed}'
                    outcomes = [('A', 'A'), ('A', 'B')] if arm != 'augmented' else [('A', 'A')] * 2
                    write(work / 'evaluations' / (name + '.json'), {'complete': True, 'results': results(outcomes)})
            report(work)
            for name in ('RESULTS.md', 'statistics.json', 'metrics.csv', 'table.tex', 'joint_improvement.png', 'joint_improvement.pdf'):
                self.assertGreater((work / 'reports' / name).stat().st_size, 0)

    def test_evaluation_resume_rejects_mismatched_data(self):
        import torch
        from types import SimpleNamespace
        from phase2.learning import evaluate
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.config = SimpleNamespace(max_position_embeddings=100)
            def forward(self, input_ids, attention_mask, use_cache):
                return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 32))
        scratch = ROOT / 'phase2_artifacts'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            write(work / 'lock.json', {'models': {'qwen': {'repo': 'fixture', 'revision': 'fixture'}},
                'config': {'generation_tokens': 64, 'generation_sample': 100}})
            output = work / 'eval.json'
            r = record()
            rows = evaluate(work, 'qwen', [r], output, model=Model(), tokenizer=Tokenizer())
            self.assertEqual(len(rows), 2)
            # Completion bypasses model calls; changing the dataset rejects resume.
            self.assertEqual(evaluate(work, 'qwen', [r], output), rows)
            with self.assertRaises(ValueError):
                evaluate(work, 'qwen', [record('Changed question?')], output)


if __name__ == '__main__':
    unittest.main()
