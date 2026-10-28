"""Restricted transformations with inspectable preconditions, not score cutoffs.

These produce candidates. Passing checks is not a human equivalence verdict.
"""
import difflib
import re
from collections import Counter

from .common import digest, normalized

RULES = {
    "lexical.following": (r"\b([Ww]hich|[Ww]hat)( one)? of the following\b", r"\1\2 of these",
                           "Replace the answer-list reference; following must refer to the supplied choices."),
    "lexical.type": (r"\b([Ww]hat|[Ww]hich) type of\b", r"\1 kind of",
                     "Change the question's category phrase, leaving the category and predicate intact."),
    "lexical.called": (r"\b(is|are|was|were) called\b", r"\1 referred to as",
                       "Naming construction only; quoted and context-dependent questions are skipped."),
    "lexical.purpose": (r"\bin order to (?=[a-z])", "to ",
                        "Shorten an explicit purpose marker without changing its verb phrase."),
    "lexical.approximately": (r"\bapproximately (?=\d)", "about ",
                              "Preserve the approximation and its unchanged numerical value."),
    "lexical.composition": (r"\b(is|are|was|were) made up of\b", r"\1 composed of",
                            "Composition construction; do not change the constituents."),
    "lexical.occurrence": (r"\btakes place\b(?! of)", "occurs",
                           "Replace the finite event-occurrence phrase, not 'takes the place of'."),
}
RULES.update({
    "lexical.count": (r"\bhow many (?=[A-Za-z])", "what number of ", "Count question followed by a plural count noun; parse checked."),
    "lexical.count_initial": (r"\bHow many (?=[A-Za-z])", "What number of ", "Count question followed by a plural count noun; parse checked."),
    "lexical.amount": (r"\bhow much (?=[A-Za-z])", "what amount of ", "Amount question with an explicit noun; parse checked."),
    "lexical.amount_initial": (r"\bHow much (?=[A-Za-z])", "What amount of ", "Amount question with an explicit noun; parse checked."),
    "lexical.central_idea": (r"\bmain idea\b", "central idea", "Reading-comprehension topic phrase; no topic supplied."),
    "lexical.central_point": (r"\bmain point\b", "central point", "Preserve the requested central point."),
    "lexical.author_aim": (r"\bauthor(['’]s) purpose\b", r"author\1 aim", "Preserve authorial intent, not the function of a physical object."),
    "lexical.text_aim": (r"\bpurpose of the (passage|text|article)\b", r"aim of the \1", "Preserve the text's rhetorical purpose."),
    "lexical.percent": (r"\b([Ww]hat) percent of\b", r"\1 percentage of", "Equivalent percentage question; quantities and population unchanged."),
    "lexical.necessity": (r"\b(is|are|was|were) required\b", r"\1 needed", "Preserve an explicit necessity construction."),
    "lexical.before": (r"\bprior to\b", "before", "Preserve temporal precedence without adding a definition."),
    "lexical.after": (r"\bsubsequent to\b", "after", "Preserve temporal succession."),
    "lexical.simultaneous": (r"\bat the same time\b(?! as)", "simultaneously", "Preserve simultaneous timing; not an as-complement."),
    "lexical.cause_phrase": (r"\bbecause of\b", "as a result of", "Preserve an explicit causal preposition and its complement."),
    "lexical.increase_noun": (r"\ban increase in\b", "a rise in", "Preserve the noun construction and unchanged measured property."),
    "lexical.necessity_present": (r"\brequires\b", "needs", "Present-tense necessity verb only; checked against the parse."),
    "lexical.necessity_base": (r"\brequire\b", "need", "Base-form necessity verb only; checked against the parse."),
    "lexical.main_relation": (r"\bmain (?=(?:function|purpose|cause|reason)\b)", "primary ", "Restricted academic relation phrase, not arbitrary main/primary replacement."),
})
SHALLOW_RULES = {"lexical.following", "syntactic.choice_fronting"}
VOICE_VERBS = frozenset("absorb carry cause control form measure produce release transport".split())
SCOPE = frozenset("not n't never no none neither nor except only all every each any some both either most least more less fewer few many much several little enough always sometimes usually may might can could would should must will shall".split())
PRONOUNS = frozenset("he she it they him her them his its their this that these those we you i us our your".split())


def edits(original, variant):
    return [{"start": a, "end": b, "before": original[a:b], "after": variant[c:d]}
            for op, a, b, c, d in difflib.SequenceMatcher(a=original, b=variant, autojunk=False).get_opcodes()
            if op != "equal"]


def literals(text):
    return Counter(re.findall(r"\d+(?:[.,]\d+)*(?:\s*[%°])?|\b(?:not|never|except|only|least|most)\b", text.casefold()))


def candidate_guard(original, text, choices):
    if normalized(original) == normalized(text):
        return "unchanged"
    if literals(original) != literals(text):
        return "protected_literal_changed"
    if original.count("?") != text.count("?"):
        return "question_mark_changed"
    # Check every answer option symmetrically, without accessing the correct letter.
    for choice in choices:
        words = normalized(choice)
        if words and (f" {words} " in f" {normalized(text)} ") and not (f" {words} " in f" {normalized(original)} "):
            return "new_answer_option_text"
    if "  " in text or not text.strip():
        return "malformed_spacing"
    return None


class Engine:
    def __init__(self):
        import spacy
        import lemminflect  # registers inflection extension; never generates text
        self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
        self.voice_forms = {form.casefold() for verb in VOICE_VERBS
                            for forms in lemminflect.getAllInflections(verb).values() for form in forms}
        self.environment = {"spacy": spacy.__version__, "parser": self.nlp.meta,
                            "lemminflect": getattr(lemminflect, "__version__", "unknown")}

    def _roles(self, question):
        """Recognize the restricted two-participant voice construction."""
        doc = self.nlp(question)
        if len(list(doc.sents)) != 1:
            return None
        root = next(t for t in doc if t.head == t)
        subjects = [t for t in root.children if t.dep_ in {"nsubj", "nsubjpass"}]
        if len(subjects) != 1:
            return None
        passive = any(t.dep_ == "auxpass" for t in root.children)
        if passive:
            by = [t for t in root.children if t.text.lower() == "by" and t.dep_ in {"agent", "prep"}]
            actors = [t for prep in by for t in prep.children if t.dep_ in {"pobj", "pcomp"}]
            patients = subjects
        else:
            actors = subjects
            patients = [t for t in root.children if t.dep_ == "dobj"]
        if len(actors) != 1 or len(patients) != 1:
            return None
        def phrase(token):
            values = list(token.subtree)
            return normalized(doc[values[0].i:values[-1].i + 1].text)
        actor, patient = phrase(actors[0]), phrase(patients[0])
        return {"predicate": root.lemma_, "actor": actor, "patient": patient,
                "requested_role": "actor" if actor.startswith(("what", "which")) else "patient" if patient.startswith(("what", "which")) else None,
                "tense": "past" if root.tag_ == "VBD" or any(t.text in {"did", "was", "were"} for t in root.children) else "present"}

    def _voice(self, question):
        if not re.match(r"^(What|Which)\b", question) or not question.endswith("?"):
            return None
        words = set(re.findall(r"\b[\w']+\b", question.casefold()))
        if not words & self.voice_forms:
            return None
        if words & SCOPE or words & PRONOUNS or any(c in question for c in ',;:\"\n_()'):
            return None
        doc = self.nlp(question)
        if len(list(doc.sents)) != 1:
            return None
        root = next(t for t in doc if t.head == t)
        if root.pos_ != "VERB" or root.lemma_ not in VOICE_VERBS:
            return None
        subjects = [t for t in root.children if t.dep_ == "nsubj"]
        objects = [t for t in root.children if t.dep_ == "dobj"]
        aux = [t for t in root.children if t.dep_ == "aux"]
        if len(subjects) != 1 or len(objects) != 1:
            return None
        subj, obj = subjects[0], objects[0]
        # Simple noun phrases only: no coordination, relatives, embedded clauses,
        # possessive reference, nominal negation, or ambiguous PP attachment.
        allowed = {"det", "amod", "compound", "nummod"}
        for head in (subj, obj):
            if head.pos_ not in {"NOUN", "PROPN", "PRON"}:
                return None
            if any(t != head and t.dep_ not in allowed for t in head.subtree):
                return None
        s = list(subj.subtree)
        o = list(obj.subtree)
        used = {t.i for t in s + o + aux + [root]}
        if any(t.i not in used and t.text != "?" for t in doc):
            return None
        if [t.i for t in s] != list(range(s[0].i, s[-1].i + 1)) or [t.i for t in o] != list(range(o[0].i, o[-1].i + 1)):
            return None
        subject = doc[s[0].i:s[-1].i + 1].text
        object_ = doc[o[0].i:o[-1].i + 1].text
        forms = root._.inflect("VBN")
        if not forms:
            return None
        past = "Past" in root.morph.get("Tense") or any(a.text == "did" for a in aux)
        be = ("were" if "Plur" in obj.morph.get("Number") else "was") if past else ("are" if "Plur" in obj.morph.get("Number") else "is")
        if s[0].i == 0 and not aux and root.tag_ in {"VBZ", "VBP", "VBD"}:
            # Which organ produces insulin? -> By which organ is insulin produced?
            text = f"By {subject[0].lower() + subject[1:]} {be} {object_} {forms}?"
            rule = "syntactic.subject_passive"
        elif o[0].i == 0 and len(aux) == 1 and aux[0].text in {"do", "does", "did"} and s[0].text.casefold() in {"a", "an", "the"}:
            # What does a thermometer measure? -> What is measured by a thermometer?
            text = f"{object_} {be} {forms} by {subject[0].lower() + subject[1:]}?"
            rule = "syntactic.object_passive"
        else:
            return None
        # A parser is an extra structural check, not evidence of semantic equivalence.
        target = self.nlp(text)
        target_roots = [t for t in target if t.head == t]
        if len(target_roots) != 1 or target_roots[0].lemma_ != root.lemma_:
            return None
        if not any(t.dep_ == "auxpass" for t in target):
            return None
        return rule, text

    def _active(self, question):
        """Reverse a simple passive while retaining both explicit arguments."""
        if not re.match(r"^(What|Which)\b", question):
            return None
        if " by " not in question:
            return None
        words = set(re.findall(r"\b[\w']+\b", question.casefold()))
        if words & (SCOPE | PRONOUNS) or any(c in question for c in ',;:\"\n_()'):
            return None
        doc = self.nlp(question)
        if len(list(doc.sents)) != 1:
            return None
        root = next(t for t in doc if t.head == t)
        auxiliaries = [t for t in root.children if t.dep_ == "auxpass" and t.lemma_ == "be"]
        agents = [t for t in root.children if t.text == "by" and t.dep_ in {"agent", "prep"}]
        subjects = [t for t in root.children if t.dep_ in {"nsubj", "nsubjpass"}]
        if root.lemma_ not in VOICE_VERBS or len(auxiliaries) != 1 or len(agents) != 1 or len(subjects) != 1:
            return None
        objects = [t for t in agents[0].children if t.dep_ == "pobj"]
        if len(objects) != 1:
            return None
        wh, agent = subjects[0], objects[0]
        permitted = {"det", "amod", "compound", "nummod"}
        if agent.pos_ not in {"NOUN", "PROPN"}:
            return None
        if any(t != head and t.dep_ not in permitted for head in (wh, agent) for t in head.subtree):
            return None
        w, a = list(wh.subtree), list(agent.subtree)
        if w[0].i != 0 or w[0].text not in {"What", "Which"}:
            return None
        used = {t.i for t in w + a + auxiliaries + agents + [root]}
        if any(t.i not in used and t.text != "?" for t in doc):
            return None
        past = auxiliaries[0].text in {"was", "were"}
        do = "did" if past else ("do" if "Plur" in agent.morph.get("Number") else "does")
        phrase = doc[a[0].i:a[-1].i + 1].text
        if a[0].text in {"The", "A", "An"}:
            phrase = phrase[0].lower() + phrase[1:]
        wh_text = doc[w[0].i:w[-1].i + 1].text
        text = f"{wh_text} {do} {phrase} {root.lemma_}?"
        target = self.nlp(text)
        if not any(t.head == t and t.lemma_ == root.lemma_ for t in target):
            return None
        return "syntactic.passive_to_active", text

    def _function(self, question):
        match = re.fullmatch(r"What (is|was) the (function|purpose|role) of (.+)\?", question)
        if not match:
            return None
        tense, relation, phrase = match.groups()
        doc = self.nlp(phrase)
        roots = [t for t in doc if t.head == t]
        if len(roots) != 1 or roots[0].pos_ not in {"NOUN", "PROPN"}:
            return None
        if any(t != roots[0] and t.dep_ not in {"det", "amod", "compound"} for t in doc):
            return None
        if set(normalized(phrase).split()) & (SCOPE | PRONOUNS):
            return None
        do = "did" if tense == "was" else ("do" if "Plur" in roots[0].morph.get("Number") else "does")
        verb = {"function": "perform", "purpose": "serve", "role": "play"}[relation]
        return "syntactic.function_question", f"What {relation} {do} {phrase} {verb}?"

    def _condition(self, question):
        """Move an explicit if/when condition without changing either clause."""
        if question.count(",") != 1 or not question.startswith(("If ", "When ")):
            return None
        condition, main = question[:-1].split(",", 1)
        main = main.strip()
        if re.search(r"\b(?:if|when|unless|otherwise|then|assuming|provided)\b", main, re.I):
            return None
        if not re.match(r"^(?:what|which|how|why|where|when)\b", main, re.I):
            return None
        if set(normalized(question).split()) & PRONOUNS or any(c in question for c in ';:\"()'):
            return None
        doc = self.nlp(question)
        comma = next((t.i for t in doc if t.text == ","), None)
        if comma is None:
            return None
        clauses = [t for t in doc if t.dep_ == "advcl" and any(c.dep_ == "mark" and c.i == 0 for c in t.children)]
        if len(list(doc.sents)) != 1 or len(clauses) != 1:
            return None
        indices = [t.i for t in clauses[0].subtree if t.text != ","]
        if indices != list(range(comma)):
            return None
        return "syntactic.condition_last", f"{main[0].upper() + main[1:]} {condition[0].lower() + condition[1:]}?"

    def _embedded(self, question):
        """Embed a subject WH question with unchanged argument order.

        Object questions use explicitly checked do/modal auxiliary inversion.
        No filler is returned for an unsupported parse.
        """
        if not question.startswith(("What ", "Which ", "How many ", "How much ")) or "of the following" in question:
            return None
        doc = self.nlp(question)
        if len(list(doc.sents)) != 1:
            return None
        wh = doc[0]
        head = wh
        while head.dep_ in {"det", "advmod", "amod"} and head.head != head:
            head = head.head
        if any(t.dep_ in {"ccomp", "csubj", "parataxis"} for t in doc):
            return None
        root = next(t for t in doc if t.head == t)
        subjects = [t for t in root.children if t.dep_ == "nsubj"]
        if root.text in {"is", "are", "was", "were"} and root.i + 1 < len(doc) and doc[root.i + 1].text == "there":
            wh_tokens = list(head.subtree)
            if [t.i for t in wh_tokens] == list(range(root.i)):
                w = doc[:root.i].text
                rest = doc[root.i + 2:-1].text
                return "syntactic.embedded_existential", f"Identify {w[0].lower() + w[1:]} there {root.text}{' ' + rest if rest else ''}."
            return None
        if root.text in {"is", "are", "was", "were"} and head.dep_ == "attr" and len(subjects) == 1:
            s = list(subjects[0].subtree)
            w = list(head.subtree)
            if [t.i for t in w] == list(range(root.i)) and [t.i for t in s] == list(range(root.i + 1, len(doc) - 1)):
                what = doc[:root.i].text
                noun = doc[root.i + 1:-1].text
                if s[0].text in {"A", "An", "The"}:
                    noun = noun[0].lower() + noun[1:]
                return "syntactic.embedded_copular", f"Identify {what[0].lower() + what[1:]} {noun} {root.text}."
        if head.dep_ in {"nsubj", "nsubjpass"} and head.head.head == head.head:
            if head == wh and head.head.lemma_ == "be":
                return None  # ambiguous copular WH assignment in the small parser
            # WH-subject word order is identical in direct/embedded questions.
            return "syntactic.embedded_subject", "Identify " + question[0].lower() + question[1:-1].rstrip() + "."
        root = next(t for t in doc if t.head == t)
        subjects = [t for t in root.children if t.dep_ == "nsubj"]
        auxiliaries = [t for t in root.children if t.dep_ == "aux"]
        allowed_aux = {"do", "does", "did", "will", "would", "can", "could", "may", "might", "should", "must"}
        if (head.dep_ != "dobj" or len(subjects) != 1 or len(auxiliaries) != 1
                or auxiliaries[0].text not in allowed_aux or root.tag_ != "VB"):
            return None
        if any(t.dep_ in {"neg", "conj", "advcl", "relcl"} for t in doc):
            return None
        subject, wh_phrase = list(subjects[0].subtree), list(head.subtree)
        if ([t.i for t in wh_phrase] != list(range(auxiliaries[0].i))
                or [t.i for t in subject] != list(range(auxiliaries[0].i + 1, root.i))):
            return None
        aux_text = auxiliaries[0].text
        verb = root._.inflect({"do": "VBP", "does": "VBZ", "did": "VBD"}.get(aux_text, "VB"))
        if aux_text not in {"do", "does", "did"}:
            verb = aux_text + " " + verb if verb else None
        if not verb:
            return None
        wh_text = doc[:auxiliaries[0].i].text
        subj_text = doc[subject[0].i:root.i].text
        if subject[0].text in {"A", "An", "The"}:
            subj_text = subj_text[0].lower() + subj_text[1:]
        rest = doc[root.i + 1:-1].text
        return "syntactic.embedded_object", f"Identify {wh_text[0].lower() + wh_text[1:]} {subj_text} {verb}{' ' + rest if rest else ''}."

    def _comparison(self, question):
        inverse = {"heavier": "lighter", "lighter": "heavier", "older": "younger", "younger": "older",
                   "larger": "smaller", "smaller": "larger", "denser": "less dense"}
        noun = r"(?:[Bb]lock|[Oo]bject|[Ss]ample|[Rr]od|[Pp]lanet) [A-Z]|[A-Z][a-z]+"
        match = re.fullmatch(rf"({noun}) is (heavier|lighter|older|younger|larger|smaller|denser) than ({noun})\. (.+\?)", question)
        if not match:
            return None
        a, adjective, b, rest = match.groups()
        if normalized(a) == normalized(b) or not rest.startswith(("Which ", "What ", "How ")):
            return None
        # Explicit named participants only; the asserted strict relation is
        # reversed together with its arguments, not merely its adjective.
        if a.startswith(("Block ", "Object ", "Sample ", "Rod ", "Planet ")):
            a = a[0].lower() + a[1:]
        return "syntactic.comparison_inverse", f"{b[0].upper() + b[1:]} is {inverse[adjective]} than {a}. {rest}"

    def _fact_order(self, question):
        # Keep this restricted to independent static properties of explicit
        # labels; event sequences and cross-references are not interchangeable.
        pieces = question.split(". ")
        if len(pieces) != 3 or not pieces[2].startswith(("Which ", "What ", "How ")):
            return None
        facts = []
        for text in pieces[:2]:
            match = re.fullmatch(r"((?:Block|Object|Sample|Rod|Planet) [A-Z]) (has|is) (.+)", text)
            if not match:
                return None
            if set(normalized(match[3]).split()) & (PRONOUNS | SCOPE | {"before", "after", "then", "because", "causes"}):
                return None
            doc = self.nlp(text)
            roots = [t for t in doc if t.head == t]
            if len(roots) != 1 or roots[0].lemma_ not in {"be", "have"} or any(t.dep_ in {"advcl", "ccomp", "relcl", "conj", "xcomp"} for t in doc):
                return None
            facts.append(match.groups())
        if facts[0][0] == facts[1][0] or any(label.lower() in predicate.lower() for _, _, predicate in facts for label, _, _ in facts):
            return None
        return "syntactic.independent_fact_order", ". ".join([pieces[1], pieces[0], pieces[2]])

    def propose(self, question):
        """Construct text using the stem alone: no options, gold or model outputs."""
        proposals, rejected = [], []
        if not question or question[0] in ".,;:!?" or "\ufffd" in question:
            return [], [{"rule": "all", "reason": "malformed_source_start_or_replacement_character"}]
        if re.search(r"\bhow much (?:percent|percentage)\b|\b(?:is|was) author's purpose\b", question, re.I):
            return [], [{"rule": "all", "reason": "malformed_source_question_construction"}]
        # Quoted text, blanks and multiple questions need dedicated rules.
        if any(c in question for c in '\"“”_') or question.count("?") > 1:
            return [], [{"rule": "all", "reason": "quoted_blank_or_multiple_question"}]
        if not question.endswith("?"):
            return [], [{"rule": "all", "reason": "requires_complete_question"}]
        if not (re.search(r"\b(?:what|which|who|whom|whose|where|when|why|how)\b", question, re.I)
                or re.match(r"^(?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Would|Will|Should|Has|Have|Had|May|Must)\b", question)):
            return [], [{"rule": "all", "reason": "missing_interrogative_structure"}]
        for rule, (pattern, replacement, _) in RULES.items():
            if rule.startswith(("lexical.count", "lexical.amount")):
                match = re.search(pattern, question)
                if not match:
                    continue
                doc = self.nlp(question)
                next_word = next((t for t in doc if t.idx == match.end()), None)
                if next_word is None or next_word.pos_ != "NOUN":
                    continue
                if next_word.text.casefold() in {"percent", "percentage"}:
                    continue
                if rule.startswith("lexical.count") and "Plur" not in next_word.morph.get("Number"):
                    continue
            if rule.startswith("lexical.necessity_") and re.search(pattern, question):
                doc = self.nlp(question)
                if not any(t.pos_ == "VERB" and t.lemma_ == "require" and t.text in {"require", "requires"} for t in doc):
                    continue
            if rule == "lexical.simultaneous" and "respectively at the same time" in question:
                rejected.append({"rule": rule, "reason": "awkward_adjacent_adverbs"})
                continue
            if rule == "lexical.called" and re.search(r"\b(?:he|she|they|you|we|I)\b", question):
                continue
            if rule == "lexical.called" and re.search(r"\bcalled (?:for|on|upon|into|to)\b", question):
                continue
            if rule == "lexical.called" and re.search(r"\bcalled (?:a|an) (?:what|which)\b", question):
                rejected.append({"rule": rule, "reason": "awkward_naming_question"})
                continue
            if rule == "lexical.occurrence" and re.search(r"\b(?:do|does|did)\b[^.!?]*\btakes place\b", question, re.I):
                rejected.append({"rule": rule, "reason": "source_do_auxiliary_with_inflected_verb"})
                continue
            if re.search(pattern, question):
                proposals.append((rule, re.sub(pattern, replacement, question, count=1)))
        # Front only an explicit answer-list phrase, not an arbitrary clause.
        match = re.match(r"^Which( one)? of the following (.+\?)$", question)
        if match:
            # Move the WHOLE 'of' phrase. Leaving a plural list noun behind
            # would produce errors such as 'which statements is correct?'.
            doc = self.nlp(question)
            start = 2 if match.group(1) else 1
            prep = doc[start]
            tokens = list(prep.subtree)
            if (prep.text == "of" and prep.head.i == start - 1
                    and [t.i for t in tokens] == list(range(start, tokens[-1].i + 1))):
                end = tokens[-1].i + 1
                # An adverb such as 'best' belongs to the predicate, even when
                # the parser incorrectly includes it in the answer-list phrase.
                following_end = start + 3
                if following_end < len(doc) and doc[following_end].pos_ == 'ADV':
                    end = following_end
                phrase = doc[start:end].text
                rest = doc[end:].text
                extra_subject = any(t.dep_ == 'nsubj' and t.head == prep.head.head and t != prep.head for t in doc)
                malformed_do = extra_subject and any(t.dep_ == 'aux' and t.lemma_ == 'do' for t in doc)
                if rest and not malformed_do and any(t.pos_ in {"VERB", "AUX"} for t in doc[end:]):
                    proposals.append(("syntactic.choice_fronting",
                                      f"{phrase[0].upper() + phrase[1:]}, which{match.group(1) or ''} {rest}"))
        # Preserve introductory facts verbatim; transform only the final question.
        boundaries = list(re.finditer(r"(?<=[.!])\s+(?=(?:What|Which|How|If|When)\b)", question))
        start = boundaries[-1].end() if boundaries else 0
        prefix, tail = question[:start], question[start:]
        voice = self._voice(tail)
        if voice:
            proposals.append((voice[0], prefix + voice[1]))
        for transformed in (self._active(tail), self._function(tail), self._condition(tail), self._embedded(tail)):
            if transformed:
                proposals.append((transformed[0], prefix + transformed[1]))
        for transformed in (self._comparison(question), self._fact_order(question)):
            if transformed:
                proposals.append(transformed)
        return proposals, rejected

    def check(self, question, proposals, choices=()):
        """Separate symmetric option/literal validation; never receives gold."""
        rejected = []
        accepted, seen = [], set()
        for rule, text in proposals:
            guard_text = text[:-1] + "?" if rule.startswith("syntactic.embedded_") else text
            reason = candidate_guard(question, guard_text, choices)
            structure = None
            if not reason and rule in {"syntactic.subject_passive", "syntactic.object_passive", "syntactic.passive_to_active"}:
                boundaries = list(re.finditer(r"(?<=[.!])\s+(?=(?:What|Which|How|If|When)\b)", question))
                start = boundaries[-1].end() if boundaries else 0
                structure = self._roles(question[start:])
                target_structure = self._roles(text[start:])
                if structure is None or target_structure is None:
                    reason = "voice_structure_unresolved"
                elif structure != target_structure:
                    reason = "participant_or_requested_role_changed"
            if reason:
                rejected.append({"rule": rule, "reason": reason})
            elif normalized(text) not in seen:
                seen.add(normalized(text))
                accepted.append({"id": digest(["v2", question, rule, text]), "family": rule.split(".")[0],
                                 "rule": rule, "text": text, "edits": edits(question, text),
                                 "collection": "shallow_control" if rule in SHALLOW_RULES else "primary_candidate",
                                 "preservation": {"rule_preconditions": rule,
                                    "recognized_voice_structure": structure,
                                    "requested_information": "unchanged by supported construction",
                                    "scope_and_arguments": "retained; parser checks are not a semantic proof"},
                                 "status": "candidate", "checks": "explicit_rule_and_literal_checks"})
        return accepted, rejected

    def generate(self, question, choices=()):
        proposals, rejected = self.propose(question)
        accepted, checked = self.check(question, proposals, choices)
        return accepted, rejected + checked
