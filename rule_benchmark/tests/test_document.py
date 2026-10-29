import unittest
from rule_benchmark.document_engine import DocumentEngine,numeric_literals
from rule_benchmark.document_dataset import sensitive_question

class DocumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.engine=DocumentEngine()

    def test_full_document_changes_both_families(self):
        text='The students opened the door. The teacher closed the window. Every day, the students often try to learn more. For example, they purchase books.'
        result,reason=self.engine.generate(text)
        self.assertIsNone(reason)
        self.assertGreaterEqual(len(result['edits']['lexical']),3)
        self.assertGreaterEqual(len(result['edits']['syntactic']),2)
        self.assertIn('The door was opened by the students.',result['syntactic'])
        self.assertEqual(result,self.engine.generate(text)[0])

    def test_protected_literals_and_quotes(self):
        text='The students opened the door. The teacher closed the window. Every day, students often buy books. The note said "for example, every day". They used 12 grams.'
        result,_=self.engine.generate(text)
        self.assertIsNotNone(result)
        for f in ('lexical','syntactic'):
            self.assertIn('"for example, every day"',result[f])
            self.assertEqual(numeric_literals(text),numeric_literals(result[f]))

    def test_no_multiline_clause_scope_change(self):
        text='If stress keeps you awake, consult a doctor\nMake time for work and entertainment.'
        _,edits=self.engine.syntactic(text,self.engine.nlp(text))
        self.assertEqual(edits,[])

    def test_no_quantifier_voice_or_indefinite_repetition(self):
        for text in ('Every student opened a door.','A boy bought a book.','A boy opened the door and closed the window.'):
            self.assertIsNone(self.engine._voice(self.engine.nlp(text)[:]))
        self.assertIsNone(self.engine._split(self.engine.nlp('A boy opened the door and closed the window.')[:]))

    def test_unsafe_lexical_mappings_absent(self):
        text='Each student is required to register. The website requires users to create passwords. The large intestine absorbs water.'
        variant,edits=self.engine.lexical(text,self.engine.nlp(text))
        self.assertEqual(variant,text)
        self.assertEqual(edits,[])

    def test_passage_surface_questions_filtered(self):
        self.assertTrue(sensitive_question('What does the underlined word mean?'))
        self.assertTrue(sensitive_question('What is the tone of the passage?'))
        self.assertFalse(sensitive_question('Why did the students visit the museum?'))

    def test_topical_about_and_modified_adverbs(self):
        text='The story is about 200 children. They will most probably arrive tomorrow.'
        variant,_=self.engine.lexical(text,self.engine.nlp(text))
        self.assertEqual(variant,text)

    def test_shared_object_not_lost(self):
        for text in ('He bought and sold a car.','She opened the door and closed it.'):
            result=self.engine._split(self.engine.nlp(text)[:])
            if 'bought' in text:self.assertIsNone(result)
            else:self.assertEqual(result[1],'She opened the door. She closed it.')

    def test_reflexive_and_nominalization_grammar(self):
        self.assertIsNone(self.engine._voice(self.engine.nlp('We construct ourselves through behavior.')[:]))
        self.assertIsNone(self.engine._nominal(self.engine.nlp('They try hard to improve their food.')[:]))
        self.assertEqual(self.engine._nominal(self.engine.nlp('Try to bring everyone.')[:])[1],'Make an attempt to bring everyone.')

    def test_time_does_not_move_to_second_event(self):
        text='After fifteen minutes, breathing began, and after four hours she opened her eyes.'
        variant,_=self.engine.syntactic(text,self.engine.nlp(text))
        self.assertNotIn('opened her eyes, after fifteen minutes',variant)

    def test_tokenizer_mapping_returns_actual_ids(self):
        from rule_benchmark.experiment import encode
        class Tokenizer:
            def apply_chat_template(self,*a,**kw):return {'input_ids':[1,2,3],'attention_mask':[1,1,1]}
        self.assertEqual(encode(Tokenizer(),{'choices':['a','b','c','d']},'Question'),[1,2,3])

    def test_raising_happen_and_multiline_quote(self):
        text='If you happen to work here, ask for help. "Every day,\nwe often try to read."'
        variant,_=self.engine.lexical(text,self.engine.nlp(text))
        self.assertEqual(variant,text)

if __name__=='__main__':unittest.main()
