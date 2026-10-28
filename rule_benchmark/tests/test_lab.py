import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rule_benchmark.common import digest, file_hash, read_json, read_rows, write_json, write_rows
from rule_benchmark.lab_inference import dataset_rows, prepare, run, summarize, guard
from rule_benchmark.lab_dataset import pack, unpack


class Tokenizer:
    def __init__(self, name):
        self.name, self.chat_template, self.eos_token_id = name, name + '-native-test-template', 2
    def encode(self, letter, add_special_tokens=False):
        return [10 + 'ABCDE'.index(letter)]
    def decode(self, ids):
        return 'ABCDE'[ids[0]-10]
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        text = messages[0]['content']
        if self.name == 'qwen' and 'oversize' in text and 'right' in text:
            return [20] * 200
        return [1 if self.name == 'llama' else 3] + [20 + sum(text[i:i+8].encode()) % 50 for i in range(0, len(text), 8)]


def small_model(name, spec, offline=False, adapter=None):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(42)
    cls, cfg = (LlamaForCausalLM, LlamaConfig) if name == 'llama' else (Qwen2ForCausalLM, Qwen2Config)
    return cls(cfg(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512)).eval()


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.threads)
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / 'scratch')
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        counts = {'train': 1, 'validation': 2, 'test': 3}
        for split, count in counts.items():
            rows = []
            for i in range(count):
                choices = ['alpha', 'beta', 'gamma', 'delta'] + (['epsilon'] if i == 1 else [])
                q = f'Which letter is correct for {split} item {i}?'
                rows.append({'id': split + str(i), 'role': split, 'question': q,
                    'variants': {'lexical': q.replace('correct', 'right'), 'syntactic': 'Identify ' + q[:-1] + '.'},
                    'context': '', 'choices': choices, 'answer': 'E' if i == 1 else 'A',
                    'source': {'repo': 'test-fixture'}, 'subject': 'test-subject'})
            write_rows(self.data / (split + '.jsonl'), rows)
        self.update_manifest(counts)
    def update_manifest(self, counts=None):
        if counts is None:
            counts = read_json(self.data / 'manifest.json')['split_originals']
        write_json(self.data / 'manifest.json', {'split_originals': counts,
            'status': 'test fixture', 'files': {s + '.jsonl': file_hash(self.data / (s + '.jsonl')) for s in counts}})
    def tearDown(self):
        self.tmp.cleanup()
    def prepared(self, cap=128):
        work = self.root / 'work'
        with patch('rule_benchmark.lab_inference.tokenizer_for', side_effect=lambda name, offline=False: Tokenizer(name)):
            prepare(self.data, work, cap)
        return work

    def test_actual_llama_and_qwen_cpu_forwards_metrics_and_resume(self):
        work = self.prepared()
        with patch('rule_benchmark.lab_inference.load', side_effect=small_model):
            for name in ('llama', 'qwen'):
                run(work, name)
                path = work / 'runs' / (name + '-test-base') / 'predictions.jsonl'
                expected = path.read_bytes()
                lines = expected.splitlines(keepends=True)
                path.write_bytes(b''.join(lines[:-2]) + lines[-2][:9])
                run(work, name, resume=True)
                self.assertEqual(path.read_bytes(), expected)
                predictions = read_rows(path)
                self.assertEqual(len(predictions), 9)
                self.assertTrue(all(len(r['letter_log_probabilities']) == r['option_count'] for r in predictions))
                self.assertEqual(read_json(path.parent / 'metrics.json')['pooled']['rewrite_pairs'], 6)
            run(work, 'llama', smoke=True)
        summarize(work)
        with (work / 'summary.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)  # smoke results excluded
        self.assertEqual({r['model'] for r in rows}, {'llama', 'qwen'})

    def test_common_eligibility_excludes_whole_group_for_both_models(self):
        rows = read_rows(self.data / 'test.jsonl')
        rows[0]['question'] += ' oversize'
        rows[0]['variants']['lexical'] += ' oversize'
        rows[0]['variants']['syntactic'] += ' oversize'
        write_rows(self.data / 'test.jsonl', rows)
        self.update_manifest()
        work = self.prepared(cap=64)
        self.assertEqual(read_json(work / 'protocol.json')['counts']['test'], 2)
        self.assertEqual(read_rows(work / 'excluded.jsonl')[0]['id'], 'test0')

    def test_corruption_fails_before_model_loading(self):
        work = self.prepared()
        with (work / 'test.jsonl').open('a') as stream:
            stream.write('{}\n')
        with patch('rule_benchmark.lab_inference.load') as load:
            with self.assertRaises(ValueError):
                run(work, 'llama')
            load.assert_not_called()

    def test_schema_rejects_unavailable_answer_and_incomplete_group(self):
        rows = read_rows(self.data / 'train.jsonl')
        rows[0]['answer'] = 'E'
        write_rows(self.data / 'train.jsonl', rows)
        self.update_manifest()
        with self.assertRaises(ValueError):
            dataset_rows(self.data)
        rows[0]['answer'] = 'A'
        rows[0]['variants'].pop('lexical')
        write_rows(self.data / 'train.jsonl', rows)
        self.update_manifest()
        with self.assertRaises(ValueError):
            dataset_rows(self.data)

    def test_private_pack_and_unpack_match_published_hashes(self):
        archive, public, target = self.root / 'lab.zip', self.root / 'public', self.root / 'installed'
        pack(self.data, archive, public)
        target.mkdir()
        (target / 'release_manifest.json').write_bytes((public / 'release_manifest.json').read_bytes())
        unpack(archive, target)
        self.assertEqual(dataset_rows(target)[0], dataset_rows(self.data)[0])
        self.assertFalse((public / 'train.jsonl').exists())
        self.assertEqual(len(read_json(public / 'question_ids.json')), 6)


if __name__ == '__main__':
    unittest.main()
