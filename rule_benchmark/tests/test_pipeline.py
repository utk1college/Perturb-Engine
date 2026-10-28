import copy
import tempfile
import unittest
from pathlib import Path
import importlib.util
from unittest.mock import patch

from rule_benchmark.build import partition, possible_duplicate_clusters
from rule_benchmark.common import digest, read_rows, write_json, write_rows, code_hash, file_hash
from rule_benchmark.engine import Engine, candidate_guard
from rule_benchmark.experiment import training_views, prompt, label_ids, probabilities, encode_training
from rule_benchmark.metrics import score, compare
from rule_benchmark.sources import normalize
from rule_benchmark.prepare import seal, frozen, export_review


def row(id_, role="train", question="Which organ produces insulin?", context=""):
    return {"id": id_, "role": role, "question": question, "context": context,
            "choices": ["pancreas", "heart", "skin", "lung"], "answer": "A",
            "source": {"repo": "test", "config": "test", "split": role}}


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def get(self, text):
        return {v["rule"]: v["text"] for v in self.engine.generate(text)[0]}

    def test_whole_list_phrase_moves_with_modifier(self):
        values = self.get("Which of the following statements about plants is true?")
        self.assertEqual(values["syntactic.choice_fronting"], "Of the following statements about plants, which is true?")

    def test_whole_list_phrase_preserves_singular_selection(self):
        values = self.get("Which of the following areas is cold?")
        self.assertEqual(values["syntactic.choice_fronting"], "Of the following areas, which is cold?")

    def test_simple_voice_changes_preserve_arguments_and_tense(self):
        self.assertEqual(self.get("Which organ produces insulin?")["syntactic.subject_passive"],
                         "By which organ is insulin produced?")
        for question, expected in (("Which gas is released by plants?", "Which gas do plants release?"),
                                   ("What was produced by the factory?", "What did the factory produce?")):
            self.assertEqual(self.engine._active(question)[1], expected)
            accepted, rejected = self.engine.generate(question)
            # The stronger v2 role checker refuses unresolved target parses.
            # en_core_web_sm sometimes tags release/produce as nouns here.
            if not any(v["rule"] == "syntactic.passive_to_active" for v in accepted):
                self.assertTrue(any(r["reason"] == "voice_structure_unresolved" for r in rejected))

    def test_function_subject_agreement(self):
        self.assertEqual(self.get("What is the role of enzymes?")["syntactic.function_question"],
                         "What role do enzymes play?")

    def test_condition_movement_and_reference_guard(self):
        self.assertEqual(self.get("If temperature increases, what happens to pressure?")["syntactic.condition_last"],
                         "What happens to pressure if temperature increases?")
        self.assertNotIn("syntactic.condition_last", self.get("When water freezes, what happens to its volume?"))
        self.assertNotIn("syntactic.condition_last", self.get("If wolves prey on deer, what happens if wolves disappear?"))

    def test_scope_and_pronouns_block_voice(self):
        for text in ("Which organ produces some insulin?", "Which organ produces no insulin?",
                     "Which organ produces its hormones?", "Which area contains few organisms?"):
            self.assertFalse(any("passive" in k for k in self.get(text)), text)

    def test_incomplete_and_quoted_source_not_forced(self):
        self.assertEqual(self.get("The energy is called the"), {})
        self.assertEqual(self.get('What is called "heat"?'), {})
        self.assertEqual(self.get("The diagnosis of a disease is called?"), {})
        self.assertNotIn("lexical.occurrence", self.get("Where does most geological activity takes place?"))

    def test_no_phrasal_called_false_positive(self):
        self.assertNotIn("lexical.called", self.get("What is called for in this situation?"))

    def test_preserve_literals_and_all_choice_leakage(self):
        self.assertEqual(candidate_guard("What is 10 cm?", "What is 11 cm?", []), "protected_literal_changed")
        self.assertEqual(candidate_guard("Which type of animal?", "Which kind of animal?", ["kind", "fish", "bird", "cat"]), "new_answer_option_text")

    def test_determinism_and_edit_reconstruction(self):
        q = "Which of the following statements about plants is true?"
        self.assertEqual(self.engine.generate(q), self.engine.generate(q))
        for v in self.engine.generate(q)[0]:
            text = q
            for change in reversed(v["edits"]):
                text = text[:change["start"]] + change["after"] + text[change["end"]:]
            self.assertEqual(text, v["text"])


class SplitTests(unittest.TestCase):
    def test_duplicate_question_quarantines_both_splits(self):
        kept, excluded, _ = partition([row("a"), row("b", "test")])
        self.assertEqual(kept, [])
        self.assertEqual(len(excluded), 2)

    def test_shared_passage_quarantines_entire_cross_split_group(self):
        rows = [row("a", question="What happens?", context="An identical passage."),
                row("b", "test", question="Why?", context="An identical passage.")]
        self.assertEqual(partition(rows)[0], [])

    def test_same_generic_question_different_passages_not_duplicates(self):
        rows = [row("a", context="Passage one."), row("b", "test", context="Passage two.")]
        self.assertEqual(len(partition(rows)[0]), 2)

    def test_conflicting_gold_excluded(self):
        a, b = row("a"), row("b")
        b["answer"] = "B"
        self.assertEqual(partition([a, b])[0], [])

    def test_history_exclusion(self):
        self.assertEqual(partition([row("a")], ["which organ produces insulin"])[0], [])

    def test_passage_stays_together_in_rule_development(self):
        rows = [row(str(i), question=f"Question {i}?", context="One passage") for i in range(20)]
        self.assertEqual(len({r["role"] for r in partition(rows)[0]}), 1)

    def test_sciq_order_and_answer_are_consistent_and_support_omitted(self):
        raw = {"question": "Which gas?", "correct_answer": "oxygen", "distractor1": "argon",
               "distractor2": "neon", "distractor3": "helium", "support": "The answer is oxygen."}
        r = normalize(raw, "allenai/sciq", "data", "test", 0, "r")
        self.assertEqual(r["choices"]["ABCD".index(r["answer"])], "oxygen")
        self.assertEqual(r["context"], "")
        self.assertEqual(r, normalize(raw, "allenai/sciq", "data", "test", 0, "r"))


def predictions():
    values = []
    for id_, answers in (("a", "ABA"), ("b", "BCC")):
        for view, pred in zip(("original", "lexical", "syntactic"), answers):
            values.append({"id": id_, "view": view, "answer": "A", "prediction": pred,
                           "input_hash": digest([id_, view]), "source": "fixture"})
    return values


class MetricTests(unittest.TestCase):
    def test_denominators(self):
        m = score(predictions())
        self.assertEqual(m["original_accuracy"], .5)
        self.assertEqual(m["flip_count"], 1)
        self.assertEqual(m["flip_denominator"], 2)
        self.assertEqual(m["flip_rate"], .5)
        self.assertEqual(m["answers_changed"], 3)
        self.assertEqual(m["answer_change_rate"], .75)

    def test_undefined_flips_and_missing_versions(self):
        rows = predictions()
        rows[0]["prediction"] = "D"
        self.assertIsNone(score(rows)["flip_rate"])
        with self.assertRaises(ValueError):
            score(rows[1:])

    def test_primary_rejects_missing_rewrite(self):
        rows = [r for r in predictions() if not (r["id"] == "b" and r["view"] == "syntactic")]
        with self.assertRaises(ValueError):
            score(rows)

    def test_comparison_checks_inputs_and_paired_identity(self):
        a, b = predictions(), predictions()
        result = compare(a, b, draws=20)
        self.assertEqual(result["paired_intervals"]["original_accuracy"]["ci95"], [0, 0])
        b[0]["input_hash"] = "changed"
        with self.assertRaises(ValueError):
            compare(a, b, draws=20)

    def test_training_arms_share_counts_ids_and_order(self):
        records = [{"id": "a", "answer": "A", "inputs": {"original": [1], "lexical": [2, 3], "syntactic": [4]}}]
        clean, augmented = training_views(records, "original"), training_views(records, "augmented")
        self.assertEqual(len(clean), len(augmented))
        self.assertEqual([r["id"] for r in clean], [r["id"] for r in augmented])
        self.assertEqual([r["input_ids"] for r in clean], [[1], [1], [1]])
        self.assertEqual([r["input_ids"] for r in augmented], [[1], [2, 3], [4]])

    def test_loss_masks_prompt_and_includes_answer_and_eos(self):
        result = encode_training([{"input_ids": [1, 2, 3], "answer": "B"}], [4, 5, 6, 7], 8)
        self.assertEqual(result[0]["input_ids"], [1, 2, 3, 5, 8])
        self.assertEqual(result[0]["labels"], [-100, -100, -100, 5, 8])


class ScorerTests(unittest.TestCase):
    def test_real_cpu_forward_conditional_scores(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        model = GPT2LMHeadModel(GPT2Config(vocab_size=20, n_positions=32, n_embd=16, n_layer=1, n_head=2)).eval()
        scores = probabilities(model, [1, 2, 3], [4, 5, 6, 7])
        with torch.inference_mode():
            expected = model(torch.tensor([[1, 2, 3]])).logits[0, -1].log_softmax(-1)[[4, 5, 6, 7]].tolist()
        for x, y in zip(scores, expected):
            self.assertAlmostEqual(x, y, places=6)


class ReviewTests(unittest.TestCase):
    def fixture(self, root):
        build = root / "build"
        build.mkdir()
        groups = []
        for i, role in enumerate(("train", "validation", "test")):
            r = row(str(i), role, f"Which type of organ is described in question {i}?")
            r["variants"] = [{"id": f"candidate-{i}", "family": "lexical", "rule": "lexical.type",
                              "text": f"Which kind of organ is described in question {i}?"},
                             {"id": f"syntax-{i}", "family": "syntactic", "rule": "syntactic.embedded_subject",
                              "text": f"Identify which type of organ is described in question {i}."}]
            groups.append(r)
        write_rows(build / "primary_candidates.jsonl", groups)
        write_rows(build / "possible_duplicates.jsonl", [])
        write_json(build / "report.json", {"smoke_limit_per_source_role": None, "historical_files": {"fixture": "hash"}})
        write_json(build / "manifest.json", {"code_hash": code_hash(), "files": {
            p.name: file_hash(p) for p in build.iterdir()}})
        review = root / "review.csv"
        export_review(build, review)
        import csv
        with review.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        for r in records:
            r.update(same_meaning="yes", same_answer="yes", grammatical="yes", reviewer="test fixture")
        with review.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        return build, review

    def test_review_to_seal_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / "scratch") as tmp:
            root = Path(tmp)
            build, review = self.fixture(root)
            sealed = root / "sealed"
            seal(build, review, None, sealed)
            self.assertEqual(frozen(sealed)["counts"]["train"], 1)
            with (sealed / "test.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("{}\n")
            with self.assertRaises(ValueError):
                frozen(sealed)

    def test_review_text_cannot_be_changed(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / "scratch") as tmp:
            root = Path(tmp)
            build, review = self.fixture(root)
            text = review.read_text(encoding="utf-8-sig").replace("Which kind", "Which wrong kind")
            review.write_text(text, encoding="utf-8-sig")
            with self.assertRaises(ValueError):
                seal(build, review, None, root / "sealed")


@unittest.skipUnless(importlib.util.find_spec("peft"), "PEFT is installed in the v3 test environment")
class AdapterSmokeTests(unittest.TestCase):
    def test_real_cpu_lora_training_save_and_reload(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM, TrainingArguments
        from rule_benchmark.experiment import train, checked_adapter
        def load(_):
            torch.manual_seed(7)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=24, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                max_position_embeddings=64, pad_token_id=0, eos_token_id=9))
            class Tokenizer:
                pad_token_id, eos_token_id = 0, 9
                def save_pretrained(self, path):
                    write_json(Path(path) / "test_tokenizer.json", {"test_only": True})
            return model, Tokenizer()
        def cpu_arguments(**kwargs):
            # Exercise the actual training function with a tiny CPU model;
            # GPU quantization and the 8-bit optimizer require the lab GPU.
            kwargs.update(fp16=False, optim="adamw_torch", use_cpu=True, disable_tqdm=True)
            return TrainingArguments(**kwargs)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / "scratch") as tmp:
            work = Path(tmp)
            records = [{"id": "fixture", "answer": "A", "inputs": {"original": [1, 2, 3], "lexical": [1, 2, 4], "syntactic": [1, 3, 2]}}]
            write_rows(work / "train.jsonl", records)
            protocol = {"code_hash": code_hash(), "files": {"train.jsonl": file_hash(work / "train.jsonl")},
                "label_ids": [4, 5, 6, 7], "eos_id": 9, "final_seeds": [42],
                "training": {"rank": 2, "alpha": 4, "dropout": 0, "epochs": 1, "learning_rate": .001,
                    "micro_batch": 1, "gradient_accumulation": 1, "warmup_ratio": 0,
                    "weight_decay": 0, "max_grad_norm": 1, "lr_scheduler": "linear"}}
            write_json(work / "protocol.json", protocol)
            with patch("rule_benchmark.experiment.load_model", load), patch("transformers.TrainingArguments", cpu_arguments):
                train(work, "augmented", 42)
            model, _ = load(protocol)
            checked_adapter(work, work / "augmented-seed42" / "adapter", model)
            self.assertEqual(__import__('json').loads((work / "augmented-seed42" / "run.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
