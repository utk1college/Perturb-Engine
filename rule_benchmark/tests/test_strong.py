import unittest
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from rule_benchmark.strong_engine import StrongEngine, protected
from rule_benchmark.strong_sources import medical_row


class StrongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = StrongEngine()

    def test_composed_lexical_and_trace(self):
        q = "What is the main purpose of the apparatus that is made up of copper?"
        values, _ = self.engine.generate(q)
        primary = [v for v in values if v["family"] == "lexical" and v["collection"] == "primary_candidate"]
        self.assertEqual(len(primary), 1)
        self.assertGreaterEqual(len(primary[0]["steps"]), 2)
        self.assertEqual(primary[0]["steps"][0]["before"], q)
        self.assertEqual(primary[0]["steps"][-1]["after"], primary[0]["text"])
        self.assertEqual(values, self.engine.generate(q)[0])

    def test_fact_voice_keeps_participants(self):
        q = "The enzyme produces glucose. Which organ produces insulin?"
        values, _ = self.engine.generate(q)
        primary = [v for v in values if v["family"] == "syntactic" and v["collection"] == "primary_candidate"]
        self.assertEqual(len(primary), 1)
        self.assertIn("Glucose is produced by the enzyme.", primary[0]["text"])
        self.assertEqual(protected(q), protected(primary[0]["text"]))

    def test_scope_and_reference_skip_fact(self):
        for q in ("Every enzyme produces glucose. What is glucose?",
                  "The enzyme does not produce glucose. What is glucose?",
                  "It produces glucose. What is glucose?",
                  "The enzyme produces glucose and starch. What is glucose?"):
            self.assertEqual(self.engine._fact_voice(q), [])

    def test_mild_list_reference_not_primary(self):
        values, _ = self.engine.generate("Which of the following is correct?")
        self.assertFalse(any(v["collection"] == "primary_candidate" for v in values))

    def test_unsupported_source_cannot_enter_through_new_rules(self):
        for q in ('What is "known as" a name?', 'The object is known as X.',
                  'What is known as X? Which is correct?'):
            self.assertEqual(self.engine.generate(q)[0], [])

    def test_options_checked_against_original(self):
        q = "What is the main purpose of the apparatus that is made up of copper?"
        values, _ = self.engine.generate(q, ["primary", "composed", "aim", "copper"])
        self.assertFalse(any("primary" in v["text"] or "composed" in v["text"] for v in values))

    def test_medical_explanations_never_enter_input(self):
        raw = dict(question="Which drug is indicated?", opa="a", opb="b", opc="c", opd="d", cop=2,
                   choice_type="single", subject_name="Pharmacology", exp="SECRET RATIONALE")
        row = medical_row(raw, "revision", "validation", 1)
        self.assertEqual(row["answer"], "C")
        self.assertNotIn("SECRET", str(row))
        self.assertEqual(row["role"], "validation")
        for change in ({"cop": -1}, {"cop": True}, {"choice_type": "multi"}):
            with self.assertRaises(ValueError):
                medical_row({**raw, **change}, "revision", "validation", 1)

    def test_build_review_release_and_lab_schema(self):
        from rule_benchmark.common import write_rows, write_json, file_hash, read_rows
        from rule_benchmark.strong_build import run
        from rule_benchmark.prepare import export_review, seal
        from rule_benchmark.strong_release import release
        from rule_benchmark.lab_inference import dataset_rows
        with tempfile.TemporaryDirectory(dir="scratch") as temporary:
            root = Path(temporary)
            source, built, sealed, released = [root / n for n in ("source", "build", "seal", "release")]
            rows = []
            for i, split in enumerate(("train", "validation", "test")):
                rows.append(dict(id=str(i), role=split, context="", subject="science",
                    source={"repo": "fixture", "config": "science", "split": split},
                    question=f"The enzyme produces glucose. What is the main purpose of apparatus {i} that is made up of copper?",
                    choices=["heating", "cooling", "storage", "transport"], answer="A"))
            rows.append({**rows[0], "id": "no-rewrite", "question": "Untransformable source statement."})
            write_rows(source / "questions.jsonl", rows)
            write_json(source / "manifest.json", {"questions_sha256": file_hash(source / "questions.jsonl")})
            history = root / "history.json"
            history.write_text(json.dumps([{"question": "Previously evaluated question"}]))
            run(SimpleNamespace(source=source, output=built, history=[history], limit=None,
                                development_only=False, per_source_budget=None, workers=2))
            self.assertEqual(len(read_rows(built / "primary_candidates.jsonl")), 3)
            self.assertEqual(len(read_rows(built / "groups.jsonl")), 4)
            self.assertEqual(len(read_rows(built / "train.jsonl")), 1)
            self.assertTrue(all(r["variants"] for r in read_rows(built / "train.jsonl")))
            from rule_benchmark.filter_candidate_splits import export
            cleaned = root / "nonempty"
            summary = export(built, cleaned)
            self.assertEqual(summary["counts"]["train"]["excluded_no_accepted_rewrite"], 1)
            self.assertEqual(summary["counts"]["train"]["exported_groups"], 1)
            for split in ("train", "validation", "test"):
                self.assertTrue(all(r["variants"] for r in read_rows(cleaned / f"{split}.jsonl")))
            review = root / "review.csv"
            export_review(built, review)
            with review.open(encoding="utf-8-sig", newline="") as stream:
                records = list(csv.DictReader(stream))
            # Synthetic fixtures only; never fabricate production reviews.
            for record in records:
                record.update(same_meaning="yes", same_answer="yes", grammatical="yes", reviewer="unit-test-fixture")
            with review.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            seal(built, review, None, sealed)
            release(sealed, released)
            self.assertEqual({k: len(v) for k, v in dataset_rows(released)[0].items()},
                             {"train": 1, "validation": 1, "test": 1})
            with self.assertRaises(FileExistsError):
                release(sealed, released)


if __name__ == "__main__":
    unittest.main()
