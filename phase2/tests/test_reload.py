"""CPU regressions for strict reload diagnostics and consistent loading precision."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from phase2.learning import load, parity_report, score_continuations
from phase2.common import ROOT, read, write


def prediction(answer='A', delta=0):
    return {'answer': answer, 'log_probabilities': {k: -1.0 + delta for k in 'ABCD'}}


class ReloadTests(unittest.TestCase):
    def test_real_mixed_precision_wrapper_and_raw_reload_match(self):
        import torch
        torch.manual_seed(42)
        class Model(torch.nn.Module):
            def __init__(self, wrapped):
                super().__init__()
                self.linear = torch.nn.Linear(16, 32)
                self.wrapped = wrapped
                self._phase2_compute_dtype = torch.bfloat16
            def forward(self, input_ids, **kwargs):
                inputs = torch.nn.functional.one_hot(input_ids, 16).float()
                if self.wrapped:
                    # Mimic Accelerate: autocast forward, convert logits to FP32.
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        logits = self.linear(inputs).float()
                else:
                    logits = self.linear(inputs)
                return SimpleNamespace(logits=logits)
        trained, reloaded = Model(True), Model(False)
        reloaded.load_state_dict(trained.state_dict())
        # Reproduce the OLD mismatch, rather than just mocking equal outputs.
        seq = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            old_before = trained(input_ids=seq).logits
            old_after = reloaded(input_ids=seq).logits
        self.assertFalse(torch.equal(old_before, old_after))
        before = score_continuations(trained, [[1, 2, 3]], [2], 0)
        after = score_continuations(reloaded, [[1, 2, 3]], [2], 0)
        self.assertEqual(before, after)

    def recovery_fixture(self, work):
        records = [{'id': str(i), 'variants': {'syntactic': {'text': 'fixture'}}} for i in range(2)]
        spec = {'repo': 'Qwen/test', 'revision': 'pinned'}
        identity = {'model': 'qwen', 'arm': 'augmented', 'seed': 42, 'lr': 5e-5,
                    'epochs': 1, 'max_steps': 10, 'data_hash': 'data', 'config_hash': 'config',
                    'model_revision': spec, 'code_hash': 'old-code'}
        folder = work / 'runs/pilot-qwen'
        write(folder / 'manifest.json', {'identity': identity, 'status': 'failed'})
        previous = parity_report([prediction()] * 4, [prediction(delta=.3)] * 4)
        previous['method'] = 'independent fresh pinned base + saved adapter; same non-quantized precision'
        previous['requests'] = [{'id': r['id'], 'axis': a} for r in records for a in ('original', 'syntactic')]
        write(folder / 'reload_parity.json', previous)
        return records, spec, folder

    def test_recovery_reuses_adapter_and_preserves_failed_evidence(self):
        from phase2.experiment import recover_pilot
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            records, spec, folder = self.recovery_fixture(work)
            original = (folder / 'reload_parity.json').read_bytes()
            write(work / 'lock.json', {'models': {'qwen': spec}, 'config_hash': 'config'})
            with patch('phase2.experiment.frozen_data', return_value=({'dev': records}, {'data_hash': 'data'})), \
                 patch('phase2.experiment.code_hash', return_value='new-code'), \
                 patch('phase2.experiment.adapter_hash', return_value='adapter'), \
                 patch('phase2.experiment.load', return_value=(object(), object())) as loader, \
                 patch('phase2.experiment.predict_batch', return_value=[prediction()] * 4), \
                 patch('phase2.experiment.train') as trainer, \
                 patch('phase2.experiment.evaluate') as evaluator:
                recover_pilot(work, 'qwen')
                recover_pilot(work, 'qwen')  # Idempotent verification/evaluation resume.
                trainer.assert_not_called()
                loader.assert_called_once()
                self.assertEqual(evaluator.call_count, 2)
            self.assertEqual(read(folder / 'manifest.json')['status'], 'complete')
            self.assertEqual(read(folder / 'manifest.json')['identity']['code_hash'], 'old-code')
            self.assertEqual((folder / 'reload_parity.json').read_bytes(), original)

    def test_recovery_still_rejects_real_drift(self):
        from phase2.experiment import recover_pilot
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            records, spec, folder = self.recovery_fixture(work)
            write(work / 'lock.json', {'models': {'qwen': spec}, 'config_hash': 'config'})
            with patch('phase2.experiment.frozen_data', return_value=({'dev': records}, {'data_hash': 'data'})), \
                 patch('phase2.experiment.code_hash', return_value='new-code'), \
                 patch('phase2.experiment.adapter_hash', return_value='adapter'), \
                 patch('phase2.experiment.load', return_value=(object(), object())), \
                 patch('phase2.experiment.predict_batch', return_value=[prediction(delta=.03)] * 4), \
                 patch('phase2.experiment.evaluate') as evaluator:
                with self.assertRaises(RuntimeError):
                    recover_pilot(work, 'qwen')
                evaluator.assert_not_called()
            self.assertEqual(read(folder / 'manifest.json')['status'], 'failed')
            self.assertFalse(read(folder / 'reload_parity.autocast.json')['passed'])

    def test_identical(self):
        self.assertTrue(parity_report([prediction()], [prediction()])['passed'])

    def test_score_drift(self):
        self.assertFalse(parity_report([prediction()], [prediction(delta=.021)])['passed'])

    def test_answer_flip(self):
        self.assertFalse(parity_report([prediction()], [prediction('B')])['passed'])

    def test_nonfinite_in_any_letter(self):
        for value in (float('nan'), float('inf')):
            after = prediction()
            after['log_probabilities']['D'] = value
            result = parity_report([prediction()], [after])
            self.assertFalse(result['passed'])
            self.assertFalse(result['finite_scores'])
            json.dumps(result, allow_nan=False)

    def test_empty_or_mismatched(self):
        for before, after in (([], []), ([prediction()], [])):
            with self.assertRaises(ValueError):
                parity_report(before, after)

    def test_all_loading_modes_prepare_same_precision(self):
        for training, adapter in ((False, None), (True, None), (False, 'adapter')):
            with self.subTest(training=training, adapter=adapter):
                model = MagicMock()
                tokenizer = SimpleNamespace(chat_template='chat', eos_token_id=1, eos_token='eos')
                transformers = SimpleNamespace(
                    AutoModelForCausalLM=SimpleNamespace(from_pretrained=MagicMock(return_value=model)),
                    AutoTokenizer=SimpleNamespace(from_pretrained=MagicMock(return_value=tokenizer)),
                    BitsAndBytesConfig=MagicMock())
                prepare = MagicMock(return_value=model)
                peft = SimpleNamespace(prepare_model_for_kbit_training=prepare,
                    LoraConfig=MagicMock(), get_peft_model=MagicMock(return_value=model),
                    PeftModel=SimpleNamespace(from_pretrained=MagicMock(return_value=model)))
                lock = {'models': {'qwen': {'repo': 'Qwen/test', 'revision': 'pinned'}},
                        'config': {'rank': 16, 'alpha': 32, 'dropout': .05}}
                with patch.dict('sys.modules', {'transformers': transformers, 'peft': peft}), \
                     patch('phase2.learning.cuda_setup', return_value='bf16'), \
                     patch('phase2.learning.read', side_effect=lambda p: lock if p.name == 'lock.json'
                           else {'base_model_name_or_path': 'Qwen/test'}), \
                     patch('phase2.learning.adapter_hash'):
                    load('work', 'qwen', training=training, adapter=adapter)
                prepare.assert_called_once_with(model, use_gradient_checkpointing=training,
                    gradient_checkpointing_kwargs={'use_reentrant': False})
                model.train.assert_called_once_with(training)
                self.assertEqual(peft.get_peft_model.call_count, int(training))
                self.assertEqual(peft.PeftModel.from_pretrained.call_count, int(adapter is not None))


if __name__ == '__main__':
    unittest.main()
