import inspect
import unittest
from unittest.mock import patch

from rule_benchmark.engine import Engine
from rule_benchmark.prepare import selected
from rule_benchmark.extended_sources import external_row, options
from rule_benchmark.experiment import prompt, encode_training, training_views
from rule_benchmark.metrics import score, breakdown, compare
from rule_benchmark.tests.test_pipeline import predictions
from rule_benchmark.sources import source_issue


class RefactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_proposals_have_no_answer_or_choices_argument(self):
        self.assertEqual(list(inspect.signature(self.engine.propose).parameters), ["question"])

    def test_shallow_changes_cannot_fill_primary(self):
        values, _ = self.engine.generate("Which of the following is correct?")
        self.assertIsNone(selected({"id": "x", "variants": values}))
        self.assertTrue(all(v["collection"] == "shallow_control" for v in values))

    def test_choice_fronting_leaves_predicate_adverb_in_place(self):
        q = 'Which of the following best explains why lignin is important to land plants?'
        values, _ = self.engine.generate(q)
        self.assertIn('Of the following, which best explains why lignin is important to land plants?',
                      [v['text'] for v in values])
        self.assertFalse(any('following best,' in v['text'] for v in values))

    def test_choice_fronting_rejects_source_with_extra_subject(self):
        q = "Which of the following ways did Zhu Hong's argument take place?"
        values, _ = self.engine.generate(q)
        self.assertFalse(any(v['rule'] == 'syntactic.choice_fronting' for v in values))

    def test_substantive_pair_and_embedded_word_order(self):
        q = "What type of energy is required for this reaction?"
        values, _ = self.engine.generate(q)
        pair = selected({"id": "x", "variants": values})
        self.assertEqual(set(pair), {"lexical", "syntactic"})
        self.assertEqual(pair["syntactic"]["text"], "Identify what type of energy is required for this reaction.")
        values = self.engine.generate("What does the heart produce?")[0]
        self.assertFalse(any(v["rule"] == "syntactic.embedded_subject" for v in values))
        self.assertIn("Identify what the heart produces.", [v["text"] for v in values])

    def test_quantitative_embedding_and_modal_preservation(self):
        values, _ = self.engine.generate("How many pencils does the student require?")
        self.assertIn("Identify how many pencils the student requires.", [v["text"] for v in values])
        values, _ = self.engine.generate("How many pencils will the student require?")
        self.assertIn("Identify how many pencils the student will require.", [v["text"] for v in values])

    def test_voice_role_reversal_is_rejected(self):
        q = "Which organ produces insulin?"
        values, rejected = self.engine.check(q, [("syntactic.subject_passive", "Which organ is produced by insulin?")])
        self.assertEqual(values, [])
        self.assertEqual(rejected[0]["reason"], "participant_or_requested_role_changed")

    def test_content_count_and_copular_rewrites(self):
        values, _ = self.engine.generate("What is the main idea of the passage?")
        pair = selected({"id": "reading", "variants": values})
        self.assertEqual(pair["lexical"]["text"], "What is the central idea of the passage?")
        self.assertEqual(pair["syntactic"]["text"], "Identify what the main idea of the passage is.")
        values, _ = self.engine.generate("How many pencils does the student require?")
        self.assertIn("What number of pencils does the student require?", [v["text"] for v in values])
        for q in ["How many more pencils are required?", "How much does a pencil cost?", "How many of the pencils are blue?"]:
            self.assertFalse(any(v["rule"].startswith(("lexical.count", "lexical.amount")) for v in self.engine.generate(q)[0]))
        values, _ = self.engine.generate("How many students are there in my class?")
        self.assertIn("Identify how many students there are in my class.", [v["text"] for v in values])
        self.assertFalse(self.engine.generate("How much percent does he lose?")[0])

    def test_comparison_reverses_arguments_and_relation(self):
        q = "Block A is heavier than block B. Which block has more mass?"
        variants, _ = self.engine.generate(q)
        self.assertIn("Block B is lighter than block A. Which block has more mass?", [v["text"] for v in variants])

    def test_only_independent_static_facts_can_move(self):
        q = "Block A has a mass of 4 kg. Block B has a mass of 6 kg. Which block is heavier?"
        values, _ = self.engine.generate(q)
        self.assertIn("Block B has a mass of 6 kg. Block A has a mass of 4 kg. Which block is heavier?", [v["text"] for v in values])
        q = "Block A heats block B. Block B melts. Which block transfers heat?"
        self.assertFalse(any(v["rule"] == "syntactic.independent_fact_order" for v in self.engine.generate(q)[0]))

    def test_context_is_preserved_byte_for_byte(self):
        prefix = "A plant grows in sunlight. "
        q = prefix + "What type of energy is required for growth?"
        variants, _ = self.engine.generate(q)
        self.assertTrue(variants)
        self.assertTrue(all(v["text"].startswith(prefix) for v in variants))

    def test_five_choice_reference_and_rationale_omission(self):
        raw = {"question": "What quantity is required?", "options": [f"{c})value {c}" for c in "ABCDE"],
               "correct": "E", "rationale": "SECRET ANSWER EXPLANATION"}
        row = external_row(raw, "google-deepmind/AQuA", "revision", "mathematics", "train", 1)
        self.assertEqual(row["answer"], "E")
        self.assertEqual(len(row["choices"]), 5)
        self.assertNotIn("SECRET", str(row))
        self.assertIn("E. value E", prompt(row, row["question"])[0]["content"])
        self.assertEqual(encode_training([{"input_ids": [1], "answer": "E"}], [2, 3, 4, 5, 6], 7)[0]["labels"], [-100, 6, 7])

    def test_multiple_correct_labels_rejected(self):
        with self.assertRaises(ValueError):
            external_row({"question": "Which?", "options": [f"({c})option {c}" for c in "ABCD"], "label": ["A", "B"]},
                         "ruixiangcui/AGIEval", "rev", "exam", "test", 0)

    def test_missing_training_family_rejected(self):
        with self.assertRaises(ValueError):
            training_views([{"id": "x", "answer": "A", "inputs": {"original": [1], "lexical": [2]}}], "augmented")

    def test_visual_references_do_not_become_text_only_tasks(self):
        self.assertEqual(source_issue({"question": "Which angle is shown below?", "context": "", "choices": ["a", "b", "c", "d"], "answer": "A"}),
                         "unresolved_visual_reference")

    def test_condition_without_standalone_comma_token_is_skipped(self):
        with patch.object(self.engine, "nlp", return_value=[]):
            self.assertIsNone(self.engine._condition("If water freezes, what happens to volume?"))

    def test_five_choice_scoring_and_metadata_integrity(self):
        values = predictions()
        for r in values:
            r.update(answer="E", prediction="E", option_count=5)
        self.assertEqual(score(values)["rewrite_pairs"], 4)
        self.assertEqual(score(values)["rewrite_accuracy"], 1)
        self.assertEqual(breakdown(values)["equal_source_average"]["original_accuracy"]["value"], 1)
        changed = [dict(r) for r in values]
        for r in changed:
            r["option_count"] = 4
        with self.assertRaises(ValueError):
            compare(values, changed, draws=5)
