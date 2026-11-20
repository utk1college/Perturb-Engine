# Fixed rule priority per axis (written 19 Nov 2026, before validation/test were built)

Decided from rule definitions and train samples only, never from model results. The same list is in
`rule_benchmark/build_mcq_final.py` (`PRIORITY`). The first rule whose rewrite passes the v3 hard checks and the
v3 SBERT + two-way NLI checks is kept. If none passes, the axis is missing for that question; nothing is forced.

**Principle:** real content or structure changes first; the near-null template rules last (fallback only).

## Lexical
1. `lex.word` (v3 POS-checked synonym swap of a content word, e.g. shortcomings → limitations)
2. Old-engine content-phrase rules: `lexical.central_idea`, `central_point`, `author_aim`, `text_aim`, `main_relation`,
   `composition`, `occurrence`, `increase_noun`, `cause_phrase`, `type`, `called`
3. Modal/temporal paraphrases: `lexical.necessity*`, `before`, `after`, `simultaneous`
4. Quantity phrases: `lexical.count*`, `amount*`, `percent` (how many → what number of)
5. `lex.phrase`, `lex.contraction`, `lexical.purpose` (in order to → to), `lexical.approximately`
6. **Fallback:** `lexical.following` (which of the following → which of these)

## Syntactic
1. Voice changes: `syntactic.subject_passive`, `object_passive`, `passive_to_active`
2. Clause moves and reorderings: `syn.move_clause`, `syntactic.condition_last`, `comparison_inverse`,
   `independent_fact_order`, `function_question`
3. v3 question restructuring: `syn.how_in_what_way`, `can_to_possible`, `polar_to_whether`, `why_to_reason`
4. Embedded-question rules: `syntactic.embedded_existential`, `embedded_copular`, `embedded_subject`, `embedded_object`
5. `syn.wh_to_imperative` ("Explain which …")
6. **Fallback:** `syntactic.choice_fronting` (which of the following → of the following, which)

## Discourse (v3 only; evaluation only, never used in training)
1. `dis.title_to_end`, `dis.question_first`, `dis.drop_pleasantry`
2. **Fallback:** `dis.frame` (fixed neutral opener)

## Null control
`null.double_space`: one doubled space at a position chosen by hash of the question id. Text otherwise identical.
