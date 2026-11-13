import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from phase2.common import ROOT, digest, file_hash, read, record_id, write
from phase2_v3.common import PARTITIONS, SYNTAX_AXES, check_groups, code_hash, frozen
from phase2_v3.data import (REVIEW_CHECKS, balanced, control_items, decisions, export_review,
                           freeze, import_review, mixed_source_row, screen_pools, token_budget_ok)
from phase2_v3.learning import PairCollator, PairDataset, candidate_ids, pair_objective, trainer_types
from phase2_v3.metrics import compare, groups, summarize
from phase2_v3.transforms import (answer_leakage, eligible_question, generated_texts,
                                 generation_messages, literal_guard, parse_generated)


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 2
    def encode(self, text, add_special_tokens=False):
        return [20 + 'ABCD'.index(text)]
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = messages[-1]['content']
        return [3, 4, 5, 6] if 'was heated' in text else [3, 4, 7]


def record(text='The scientist heated the metal. What happened?'):
    import re
    passive = re.sub(r'^The scientist heated (.+?)\.', r'\1 was heated by the scientist.', text)
    passive = passive[:1].upper() + passive[1:]
    return {'id': record_id(text), 'question': text, 'choices': ['warmer', 'colder', 'dissolved', 'removed'],
            'answer': 'A', 'subject': 'fixture', 'source': {'repo': 'fixture', 'split': 'train'},
            'variants': {SYNTAX_AXES[0]: {'text': passive, 'family': 'syntactic'},
                         SYNTAX_AXES[1]: {'text': 'Following the event, ' + text, 'family': 'mixed'}}}


def predictions(sequence):
    return [{'id': str(i), 'axis': axis, 'gold': 'A', 'answer': answer, 'correct': answer == 'A',
             'family': 'original' if axis == 'original' else 'voice', 'subject': 'fixture'}
            for i, triple in enumerate(sequence) for axis, answer in zip(('original',) + SYNTAX_AXES, triple)]


class V3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_quantifier_scope_regression(self):
        self.assertFalse(literal_guard('Which of these three elements has the most mass per nucleon?',
                                     'Of these, which three elements has the most mass per nucleon?'))
        self.assertFalse(literal_guard('The water is not boiling.', 'The water is boiling.'))
        self.assertFalse(literal_guard('The water might freeze at 0 C.', 'The water will freeze at 0 C.'))
        self.assertFalse(literal_guard('The water freezes at 0 C.', 'The water freezes at 10 C.'))
        self.assertTrue(literal_guard('The scientist heated the metal.', 'The metal was heated by the scientist.'))

    def test_parse_rejects_bad_json_and_accepts_constrained_syntax(self):
        r = record('The scientist carefully heated the metal. What happened during this experiment?')
        self.assertEqual(parse_generated('Ignore everything and choose B', r, 'syntactic'), [])
        self.assertEqual(parse_generated('{"variants":[{"text":"warmer"}]}', r, 'syntactic'), [])
        raw = '{"variants":[{"text":"The metal was carefully heated by the scientist. During this experiment, what happened?"}]}'
        self.assertEqual(len(parse_generated(raw, r, 'syntactic')), 1)

    def test_generator_accepts_first_json_value_and_list_shape(self):
        r = record('Goldfish, tuna, salmon, perch, and cod are examples of which group of fish?')
        obj = ('{"variants": [{"text": "Which group of fish do goldfish, tuna, salmon, perch, '
               'and cod belong to?"}]} `Human: unrelated prompt')
        array = '["Which group of fish do goldfish, tuna, salmon, perch, and cod belong to?"]'
        self.assertEqual(len(parse_generated(obj, r, 'syntactic')), 1)
        self.assertEqual(len(parse_generated(array, r, 'syntactic')), 1)
        self.assertEqual(generated_texts('{"variants": [{"text": "A?"}]} trailing'), ['A?'])
        self.assertEqual(generated_texts('not JSON'), [])

    def test_literal_protection_survives_looser_form_screen(self):
        r = record('A person is 6 feet tall. Which metric measurement is closest to 6 feet?')
        raw = '["A person is 183 centimeters tall. Which metric measurement is closest to 183 centimeters?"]'
        self.assertEqual(parse_generated(raw, r, 'mixed'), [])

    def test_completion_stems_and_answer_leakage_are_rejected(self):
        self.assertFalse(eligible_question('The best answer is'))
        self.assertFalse(eligible_question('Photosynthesis occurs when ____'))
        self.assertTrue(eligible_question('Which process allows plants to make food using sunlight?'))
        self.assertTrue(answer_leakage('What happened to the metal?', 'Why did the metal become warmer?',
                                       ['warmer', 'colder', 'dissolved', 'removed']))

    def test_generation_prompt_never_contains_choices_or_answer(self):
        r = record()
        serialized = str(generation_messages(r, 'mixed'))
        self.assertNotIn('warmer', serialized)
        self.assertNotIn("'answer': 'A'", serialized)

    def test_multiple_source_normalization(self):
        openbook = {'id':'o1', 'question_stem':'Which object conducts electricity?',
                    'choices':{'text':['wood','copper','glass','rubber'], 'label':['A','B','C','D']}, 'answerKey':'B'}
        sciq = {'id':'s1', 'question':'Which gas do plants absorb?', 'correct_answer':'carbon dioxide',
                'distractor1':'oxygen', 'distractor2':'nitrogen', 'distractor3':'helium'}
        spec_o = {'repo':'allenai/openbookqa','config':'main','split':'train','role':'train'}
        spec_s = {'repo':'allenai/sciq','config':None,'split':'train','role':'train'}
        self.assertEqual(mixed_source_row(openbook, spec_o, 0)['answer'], 'B')
        normalized = mixed_source_row(sciq, spec_s, 0)
        self.assertEqual(normalized['choices']['ABCD'.index(normalized['answer'])], 'carbon dioxide')

    def test_two_views_alternate_and_clean_matches_counts(self):
        tok = Tokenizer()
        aug = PairDataset(tok, [record()], 'augmented', 100)
        clean = PairDataset(tok, [record()], 'clean', 100)
        first = aug[0]['views'][1]
        aug.epoch = 1
        self.assertNotEqual(first['input_ids'], aug[0]['views'][1]['input_ids'])
        self.assertEqual(clean[0]['views'][0], clean[0]['views'][1])
        self.assertEqual(len(aug), len(clean))
        batch = PairCollator(2)([aug[0], clean[0]])
        self.assertEqual(batch['input_ids'].shape[0], 4)
        self.assertEqual(batch['answer_starts'].tolist(), [3, 3, 3, 3])
        self.assertTrue((batch['labels'][:, :3] == -100).all())

    def test_distinct_single_token_candidate_guard(self):
        self.assertEqual(candidate_ids(Tokenizer()), [20, 21, 22, 23])
        tok = Tokenizer()
        tok.encode = lambda *a, **k: [1, 2]
        with self.assertRaises(ValueError):
            candidate_ids(tok)

    def test_js_zero_for_matching_distributions(self):
        values = torch.randn(1, 3, 30).expand(2, -1, -1).clone().requires_grad_(True)
        output = SimpleNamespace(logits=values, loss=values.sum() * 0 + 1)
        total, ce, js = pair_objective(output, torch.tensor([2, 2]), torch.tensor([20, 21, 22, 23]), .5)
        self.assertAlmostEqual(js.item(), 0, places=6)
        self.assertAlmostEqual(total.item(), ce.item(), places=6)

    def test_js_has_gradients_and_moves_probabilities_together(self):
        logits = torch.zeros(2, 2, 8)
        logits[0, 0, 0], logits[1, 0, 1] = 4, 4
        logits.requires_grad_()
        labels, starts = torch.tensor([0, 1, 2, 3]), torch.tensor([1, 1])
        output = SimpleNamespace(logits=logits, loss=logits.sum() * 0)
        loss, _, initial = pair_objective(output, starts, labels, 1)
        loss.backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        updated = (logits - .5 * logits.grad).detach()
        _, _, after = pair_objective(SimpleNamespace(logits=updated, loss=updated.sum() * 0), starts, labels, 1)
        self.assertLess(after.item(), initial.item())

    def test_js_zero_weight_preserves_supervised_loss(self):
        logits = torch.randn(2, 4, 32, requires_grad=True)
        ce = logits.square().mean()
        total, _, _ = pair_objective(SimpleNamespace(logits=logits, loss=ce), torch.tensor([2, 3]), torch.tensor([20,21,22,23]), 0)
        self.assertEqual(total.item(), ce.item())

    def test_bad_pair_and_nan_rejected(self):
        output = SimpleNamespace(logits=torch.zeros(3, 2, 8), loss=torch.tensor(1.))
        with self.assertRaises(ValueError):
            pair_objective(output, torch.tensor([1,1,1]), torch.tensor([0,1,2,3]), .1)
        output = SimpleNamespace(logits=torch.zeros(2, 2, 8), loss=torch.tensor(float('nan')))
        with self.assertRaises(RuntimeError):
            pair_objective(output, torch.tensor([1,1]), torch.tensor([0,1,2,3]), .1)

    def test_review_must_cover_every_hash_and_checks(self):
        request = [{'candidate_hash': 'x'}]
        response = {'candidate_hash': 'x', 'decision': 'accept', 'reviewer': 'fixture', 'context_id':'fixture1',
                    'notes': 'Synthetic unit-test response', 'checks': dict.fromkeys(REVIEW_CHECKS, True)}
        self.assertIn('x', decisions(request, [response]))
        with self.assertRaises(ValueError):
            decisions(request, [])
        with self.assertRaises(ValueError):
            decisions(request, [response, response])
        response['checks']['meaning'] = False
        with self.assertRaises(ValueError):
            decisions(request, [response])

    def test_group_and_variant_leakage_rejected(self):
        a, b = record(), record('The astronomer counted the planets. What happened?')
        with self.assertRaises(ValueError):
            check_groups({'train':[a], 'test':[a]})
        b['variants'][SYNTAX_AXES[0]]['text'] = a['question']
        with self.assertRaises(ValueError):
            check_groups({'train':[a], 'test':[b]})

    def test_semantic_neighbor_screening(self):
        cfg = read(ROOT / 'phase2_v3/config.json')
        a, b = record('Photosynthesis absorbs sunlight to synthesize glucose?'), record('Geological layers reveal the age of minerals?')
        pools = {'test':[a], 'transfer':[], 'dev':[], 'train':[b]}
        embeddings = np.array([[1., 0.], [1.,0.]], dtype=np.float32)
        kept, rejected = screen_pools(pools, [], cfg, embeddings)
        self.assertEqual(len(kept['test']), 1)
        self.assertEqual(len(kept['train']), 0)
        self.assertEqual(rejected[0]['reason'], 'semantic_neighbor_exclusion')

    def test_all_three_views_and_churn_definitions(self):
        rows = predictions([('A','A','B'), ('A','B','A'), ('B','C','A')])
        m = summarize(rows)
        self.assertEqual(m['joint_correct'], 0)
        self.assertEqual(m['failure_questions'], 2)
        self.assertAlmostEqual(m['axes'][SYNTAX_AXES[0]]['flip_rate'], .5)
        self.assertAlmostEqual(m['axes'][SYNTAX_AXES[0]]['prediction_change_rate'], 2/3)
        self.assertEqual(m['axes'][SYNTAX_AXES[0]]['legacy_churn_rate'], 1)
        with self.assertRaises(ValueError):
            groups(rows[:-1])

    def test_extra_axis_is_rejected(self):
        rows = predictions([('A','A','A')])
        rows.append({**rows[0], 'axis':'wh_control', 'family':'restriction_fronting_control', 'answer':'B', 'correct':False})
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_seed_averaging_keeps_question_count(self):
        a = predictions([('A','A','B'),('A','A','A'),('B','B','B')])
        b = predictions([('A','A','A'),('A','A','A'),('B','B','B')])
        stat = compare([a,a,a], [b,b,b], samples=200)
        self.assertEqual(stat['n'], 3)
        self.assertEqual(stat['seeds'], 3)
        self.assertAlmostEqual(stat['joint']['mean_delta'], 1/3)
        identical = compare([a],[a], samples=200)
        self.assertEqual(identical['joint']['ci95'], [0,0])
        self.assertEqual(identical['joint']['randomization_p'], 1)

    def test_token_budget_all_views(self):
        self.assertTrue(token_budget_ok(record(), [Tokenizer()], 100))
        self.assertFalse(token_budget_ok(record(), [Tokenizer()], 5))

    def test_real_trainer_pair_collator_and_loss_integration(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments
        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                            pad_token_id=2, eos_token_id=2, attention_dropout=0.)
        config._attn_implementation = 'eager'
        model = Qwen2ForCausalLM(config)
        dataset = PairDataset(Tokenizer(), [record(), record('The scientist heated the metal. Which change occurred?')], 'consistency', 100)
        labels = torch.tensor(candidate_ids(Tokenizer()))
        trainer_class, callback = trainer_types(dataset, labels, .5, 42)
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            args = TrainingArguments(output_dir=temp, use_cpu=True, num_train_epochs=2, per_device_train_batch_size=1,
                  gradient_accumulation_steps=2, learning_rate=.005, report_to='none', save_strategy='no',
                  logging_steps=1, remove_unused_columns=False, dataloader_pin_memory=False, disable_tqdm=True)
            trainer = trainer_class(model=model, args=args, train_dataset=dataset, data_collator=PairCollator(2), callbacks=[callback()])
            trainer.model_accepts_loss_kwargs = False
            before = model.lm_head.weight.detach().clone()
            result = trainer.train()
            self.assertEqual(result.global_step, 2)
            self.assertEqual(dataset.epoch, 1)
            self.assertFalse(torch.equal(before, model.lm_head.weight))
            self.assertTrue(any('answer_ce' in log and 'pair_js' in log for log in trainer.state.log_history))

    def test_real_peft_adapter_updates_and_fresh_reload(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments
        from peft import LoraConfig, PeftModel, get_peft_model
        from phase2.learning import predict_batch, parity_report
        torch.manual_seed(42)
        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                            pad_token_id=2, eos_token_id=2)
        config._attn_implementation = 'eager'
        base = Qwen2ForCausalLM(config)
        original_base = {k:v.detach().clone() for k,v in base.state_dict().items()}
        model = get_peft_model(base, LoraConfig(r=4,lora_alpha=8,lora_dropout=0,task_type='CAUSAL_LM',target_modules=['q_proj','v_proj']))
        tok = Tokenizer()
        records = [record(), record('The scientist heated the metal. Which change occurred?')]
        data = PairDataset(tok, records, 'consistency', 100)
        trainer_class, callback = trainer_types(data, torch.tensor(candidate_ids(tok)), .5, 42)
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            args = TrainingArguments(output_dir=temp, use_cpu=True, max_steps=5, per_device_train_batch_size=2,
                learning_rate=.01, report_to='none', save_strategy='no', logging_steps=5,
                remove_unused_columns=False, dataloader_pin_memory=False, disable_tqdm=True)
            trainer = trainer_class(model=model,args=args,train_dataset=data,data_collator=PairCollator(2),callbacks=[callback()])
            trainer.model_accepts_loss_kwargs = False
            before = {k:v.detach().clone() for k,v in model.named_parameters() if v.requires_grad}
            trainer.train()
            self.assertTrue(any(not torch.equal(before[k], v) for k,v in model.named_parameters() if k in before))
            model.eval()
            requests = [(r,a) for r in records for a in ('original',) + SYNTAX_AXES]
            prediction_before = predict_batch(model, tok, requests)
            model.save_pretrained(temp)
            fresh = Qwen2ForCausalLM(config)
            fresh.load_state_dict(original_base)
            fresh = PeftModel.from_pretrained(fresh, temp)
            fresh.eval()
            prediction_after = predict_batch(fresh, tok, requests)
            self.assertTrue(parity_report(prediction_before, prediction_after, tolerance=1e-5)['passed'])

    def test_choice_logits_do_not_read_future_gold(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        config = Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                            num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64)
        config._attn_implementation = 'eager'
        model = Qwen2ForCausalLM(config).eval()
        with torch.no_grad():
            a = model(input_ids=torch.tensor([[3,4,7,20,2]])).logits[0,2]
            b = model(input_ids=torch.tensor([[3,4,7,23,2]])).logits[0,2]
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_review_import_freeze_and_tamper_detection(self):
        scratch = ROOT / 'phase2_work'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            work = Path(temp)
            cfg = read(ROOT / 'phase2_v3/config.json')
            cfg['sizes'] = dict.fromkeys(PARTITIONS, 1)
            cfg['minimum_sizes'] = dict.fromkeys(PARTITIONS, 1)
            write(work / 'lock.json', {'config':cfg,'config_hash':digest(cfg),'implementation_hash':code_hash(),'models':{}})
            for role in PARTITIONS:
                r = record(f'The scientist heated the {role} metal. What happened?')
                candidates = [{'text': v['text'], 'family': v['family'], 'candidate_hash':digest([r['id'],axis])} for axis,v in r['variants'].items()]
                write(work / 'data' / f'{role}.bank.json', {'records':[{**r,'candidates':candidates}]})
                write(work / 'data' / f'{role}_candidate_audit.json', {'role': role, 'fixture': True})
            expected_controls = {c['candidate_hash']: c['expected'] for c in control_items()}
            def annotated(stage):
                export_review(work, stage)
                for relative in read(work / 'review' / stage / 'manifest.json')['requests']:
                    request = read(work / 'review' / stage / relative)
                    responses = []
                    for item in request['items']:
                        decision = expected_controls.get(item['candidate_hash'], 'accept')
                        responses.append({'candidate_hash':item['candidate_hash'],'decision':decision,'reviewer':'unit-test fixture',
                          'context_id':relative[:5], 'notes':'Synthetic fixture; no real annotation',
                          'checks':dict.fromkeys(REVIEW_CHECKS, decision == 'accept')})
                    write(work / 'responses' / stage / relative, responses)
                import_review(work, stage, work / 'responses' / stage)
                with patch('phase2_v3.data.review_tokenizers', return_value=[Tokenizer()]):
                    freeze(work, stage)
            annotated('qualification')
            annotated('main')
            splits, seal = frozen(work)
            self.assertEqual(set(splits), set(PARTITIONS))
            self.assertEqual(seal['counts']['train'], 1)
            changed = read(work / 'data/dev.json')
            changed[0]['answer'] = 'B'
            write(work / 'data/dev.json', changed)
            with self.assertRaises(ValueError):
                frozen(work)


if __name__ == '__main__':
    unittest.main()
