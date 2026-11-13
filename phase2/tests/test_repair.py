import copy
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from phase2.common import ROOT, digest, read, record_id, write
from phase2.controlled import candidates, source_issue, structural_guard
from phase2.repaired_data import build_repaired, fork_data


def fixture(question):
    return {'id': record_id(question), 'question': question, 'choices': ['red', 'green', 'blue', 'orange'],
            'answer': 'A', 'subject': 'fixture', 'variants': {}}


def scratch_parent(root=ROOT):
    path = root / 'phase2_work'
    path.mkdir(parents=True, exist_ok=True)
    return path


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ignored directories do not exist in a fresh clone. Create this before
        # any tests run; never depend on alphabetical test execution order.
        cls.scratch = scratch_parent()
        import spacy
        cls.nlp = spacy.load('en_core_web_sm')

    def test_scratch_parent_created_on_fresh_checkout(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temp:
            fresh_root = Path(temp) / 'fresh-checkout'
            self.assertFalse((fresh_root / 'phase2_work').exists())
            parent = scratch_parent(fresh_root)
            with tempfile.TemporaryDirectory(dir=parent) as nested:
                self.assertTrue(Path(nested).is_dir())
            self.assertEqual(scratch_parent(fresh_root), parent)

    def test_fronting_preserves_context_math_and_scope(self):
        text = r'An equation is $x^2 + 3 = 7$. Which of the following statements are NOT correct?'
        expected = r'An equation is $x^2 + 3 = 7$. Of the following, which statements are NOT correct?'
        result = candidates(self.nlp(text))
        self.assertIn((expected, 'wh_restriction_fronting'), result)
        self.assertTrue(structural_guard(text, expected))
        self.assertEqual(text.split('Which')[0], expected.split('Of')[0])

    def test_fronting_singular_plural_and_one_guard(self):
        for tail in ('is correct', 'statement is correct', 'statements are correct', 'best describes meiosis'):
            source = 'Which of the following ' + tail + '?'
            self.assertIn(('Of the following, which ' + tail + '?', 'wh_restriction_fronting'), candidates(self.nlp(source)))
        self.assertEqual(candidates(self.nlp('Which one of these statements is correct?')), [])

    def test_incomplete_stems_and_legacy_defects_not_generated(self):
        for text in ['When red and blue light overlap, the color produced is',
                     'The equation E = mc^2 indicates that energy',
                     'Which of the following statements is',
                     'In a vacuum, an object has no',
                     'A number $x$ equals $2^{15}\\cdot3^6$. What number\'s cube equals $x$?',
                     'Which of the following is encoded by the src oncogene and catalyzes a reaction?']:
            for variant, family in candidates(self.nlp(text)):
                self.assertNotIn(family, ('voice_active_to_passive', 'voice_passive_to_active', 'sentence_split'))
                self.assertTrue(structural_guard(text, variant))
        self.assertEqual(candidates(self.nlp('If the orbit is, the force is constant.')), [])

    def test_literal_notation_guard(self):
        self.assertFalse(structural_guard(r'What is $3^6$?', r'What is $3^ 6$?'))
        self.assertFalse(structural_guard('Which graph is X <- Y -> Z?', 'Which graph is X < Y > Z?'))
        self.assertFalse(structural_guard('It is NOT correct?', 'It is correct?'))
        self.assertFalse(structural_guard('The acceleration is 3.', 'The acceleration is 4.'))
        self.assertFalse(structural_guard('The quantity is 1.5?', 'The quantity is 1,5?'))

    def test_batch_validator_pair_order_and_entailment(self):
        import numpy as np
        from types import SimpleNamespace
        from phase2.repaired_data import Backend
        calls = {}
        class SBERT:
            def encode(self, texts, **kwargs):
                calls['texts'], calls['sbert_options'] = texts, kwargs
                return np.array([[1., 0.]] * len(texts))
        class NLI:
            def predict(self, pairs, **kwargs):
                calls['pairs'], calls['nli_options'] = pairs, kwargs
                return np.array([[0., 1., 0.], [0., 1., 0.], [0., 1., 0.], [1., 0., 0.]])
        backend = Backend.__new__(Backend)
        backend.validator = SimpleNamespace(sbert=SBERT(), nli=NLI(), nli_labels=['contradiction', 'entailment', 'neutral'])
        self.assertEqual(backend.validate_many([('old1', 'new1'), ('old2', 'new2')]), [(1., True), (1., False)])
        self.assertEqual(calls['pairs'], [('old1', 'new1'), ('new1', 'old1'), ('old2', 'new2'), ('new2', 'old2')])
        self.assertEqual(calls['sbert_options']['batch_size'], 64)
        self.assertEqual(calls['nli_options']['batch_size'], 16)
        self.assertEqual(backend.validate_many([]), [])

    def test_complete_clause_preserves_pronoun_case_and_context(self):
        text = 'This is a fixed context. If I study hard, I pass the test.'
        expected = 'This is a fixed context. I pass the test if I study hard.'
        self.assertIn((expected, 'complete_adverbial_movement'), candidates(self.nlp(text)))
        text = 'Hybrids are sterile because their parents have different chromosome numbers.'
        expected = 'Because their parents have different chromosome numbers, hybrids are sterile.'
        self.assertIn((expected, 'complete_adverbial_movement'), candidates(self.nlp(text)))

    def test_all_subjects_are_retained_in_expanded_scan(self):
        from phase2.data import scan_sources
        rows = [{'question': f'fixture_{i} unique_{i} topic_{i}?', 'choices': ['r', 'g', 'b', 'y'],
                 'answer': 0, 'subject': 'not_in_old_subject_list'} for i in range(3)]
        lock = {'config': {'seed': 42, 'subject_scope': 'all', 'subjects': []}, 'sources': [
            {'repo': 'fixture', 'config': 'all', 'split': 'dev', 'role': 'dev', 'revision': 'fixture'}]}
        with tempfile.TemporaryDirectory(dir=ROOT / 'phase2_work') as temp:
            pools, _, _ = scan_sources(temp, lock, lambda *a, **kw: rows)
            self.assertEqual(len(pools['dev']), 3)

    def test_source_context_and_choices(self):
        r = fixture('Which statement is supported by the pedigree?')
        self.assertEqual(source_issue(r), 'unavailable_visual_context')
        r = fixture('Which of the following is correct?')
        r['choices'][1] = ' RED '
        self.assertEqual(source_issue(r), 'duplicate_answer_choices')
        self.assertEqual(source_issue(fixture('a' * 1801)), 'question_exceeds_predeclared_character_cap')

    def test_new_protocol_keeps_parent_and_revisions(self):
        config = read(ROOT / 'phase2/config.repair.json')
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            parent, child = Path(temp) / 'old', Path(temp) / 'new'
            old = {'config': copy.deepcopy(config), 'models': {'qwen': {'revision': 'pinned'}},
                   'validators': {}, 'sources': [{**s, 'revision': 'source-pinned'} for s in config['sources']]}
            write(parent / 'lock.json', old)
            write(parent / 'data/pools.json', {})
            previous = (parent / 'lock.json').read_bytes()
            fork_data(parent, child, ROOT / 'phase2/config.repair.json')
            self.assertEqual((parent / 'lock.json').read_bytes(), previous)
            self.assertEqual(read(child / 'lock.json')['sources'][0]['revision'], 'source-pinned')
            fork_data(parent, child, ROOT / 'phase2/config.repair.json')
            with self.assertRaises(ValueError):
                fork_data(parent, parent, ROOT / 'phase2/config.repair.json')
            write(child / 'lock.json', {'lineage': {}, 'config_hash': 'changed'})
            with self.assertRaises(ValueError):
                fork_data(parent, child, ROOT / 'phase2/config.repair.json')

    def test_build_resume_and_advisory_nli(self):
        config = read(ROOT / 'phase2/config.repair.json')
        config['sizes'] = {s: 2 for s in ('train', 'dev', 'test')}
        config['minimum_sizes'] = {s: 2 for s in ('train', 'dev', 'test')}
        config['validation_batch'] = 1
        nlp = self.nlp
        class FakeBackend:
            def nlp(self, text):
                return nlp(text)
            def validate_many(self, pairs):
                return [(.95, False) for _ in pairs]
            def other_axes(self, record, seed):
                return {}
        scratch = ROOT / 'phase2_work'
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            write(work / 'lock.json', {'config': config})
            pools = {s: [fixture(f'Which of the following describes {s} specimen {i}?') for i in range(3)] for s in config['sizes']}
            write(work / 'data/pools.json', pools)
            actual_write = write
            def interrupt(path, value):
                if str(path).endswith('dev.draft.json'):
                    raise KeyboardInterrupt('fixture interruption')
                return actual_write(path, value)
            with patch('phase2.repaired_data.write', side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    build_repaired(work, backend=FakeBackend())
            saved = (work / 'data/train.draft.json').read_bytes()
            build_repaired(work, backend=FakeBackend())
            self.assertEqual(saved, (work / 'data/train.draft.json').read_bytes())
            for split in config['sizes']:
                rs = read(work / 'data' / f'{split}.draft.json')['records']
                self.assertEqual(len(rs), 2)
                self.assertEqual(len({r['id'] for r in rs}), 2)
                self.assertFalse(rs[0]['variants']['syntactic']['nli'])
                self.assertIn('advisory', rs[0]['variants']['syntactic']['validation'])
            with (work / 'data/review.csv').open(encoding='utf-8-sig', newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 6)
            draft = read(work / 'data/test.draft.json')
            draft['build_identity'] = 'other-code'
            write(work / 'data/test.draft.json', draft)
            with self.assertRaises(ValueError):
                build_repaired(work, backend=FakeBackend())

    def test_added_dev_split_reuses_parent_revision(self):
        config = read(ROOT / 'phase2/config.repair.json')
        old_config = read(ROOT / 'phase2/config.json')
        old = {'config': old_config, 'models': {}, 'validators': {},
               'sources': [{**s, 'revision': 'same-pinned-sha'} for s in old_config['sources']]}
        with tempfile.TemporaryDirectory(dir=ROOT / 'phase2_work') as temp:
            parent, child = Path(temp) / 'old', Path(temp) / 'new'
            write(parent / 'lock.json', old)
            write(parent / 'data/pools.json', {})
            fork_data(parent, child, ROOT / 'phase2/config.repair.json')
            new = read(child / 'lock.json')
            self.assertEqual(len(new['sources']), 4)
            self.assertEqual(next(s for s in new['sources'] if s['split'] == 'dev')['revision'], 'same-pinned-sha')
            self.assertEqual(next(s for s in new['sources'] if s['split'] == 'dev')['role'], 'dev')

    def test_paired_only_freeze_removes_entire_rejected_eval_group(self):
        from phase2.data import export_review, freeze
        config = {'protocol': 'phase2-redo-v2-syntax-repair', 'minimum_sizes': {s: 1 for s in ('train', 'dev', 'test')}}
        with tempfile.TemporaryDirectory(dir=ROOT / 'phase2_work') as temp:
            work = Path(temp)
            write(work / 'lock.json', {'config': config})
            for split in config['minimum_sizes']:
                records = []
                for i in range(2):
                    r = fixture(f'Unique {split} specimen {i}?')
                    r['variants'] = {'syntactic': {'text': f'{split} unique {i}?', 'family': 'fixture'}}
                    records.append(r)
                write(work / 'data' / f'{split}.draft.json', {'records': records})
            export_review(work)
            path = work / 'data/review.csv'
            with path.open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                r['decision'], r['reviewer'], r['notes'] = ('reject' if 'specimen 0' in r['original'] else 'accept'), 'TEST FIXTURE', 'Fixture review'
            with path.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            freeze(work)
            self.assertEqual(read(work / 'data/seal.json')['counts'], {'train': 1, 'dev': 1, 'test': 1})
            for split in config['minimum_sizes']:
                self.assertNotIn('specimen 0', read(work / 'data' / f'{split}.json')[0]['question'])

    def test_freeze_prevalidates_all_splits(self):
        from phase2.data import export_review, freeze
        config = {'minimum_sizes': {'train': 1, 'dev': 2, 'test': 1}}
        scratch = ROOT / 'phase2_work'
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            write(work / 'lock.json', {'config': config})
            for split in config['minimum_sizes']:
                r = fixture('Unique ' + split + '?')
                r['variants'] = {'syntactic': {'text': split + ' unique?', 'family': 'fixture'}}
                write(work / 'data' / f'{split}.draft.json', {'records': [r]})
            export_review(work)
            path = work / 'data/review.csv'
            with path.open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                r['decision'], r['reviewer'] = 'accept', 'TEST FIXTURE'
            with path.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                freeze(work)
            self.assertFalse((work / 'data/train.json').exists())
            self.assertFalse((work / 'data/seal.json').exists())


if __name__ == '__main__':
    unittest.main()
