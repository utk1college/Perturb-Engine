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
        comma = next(t.i for t in doc if t.text == ",")
        clauses = [t for t in doc if t.dep_ == "advcl" and any(c.dep_ == "mark" and c.i == 0 for c in t.children)]
        if len(list(doc.sents)) != 1 or len(clauses) != 1:
            return None
        indices = [t.i for t in clauses[0].subtree if t.text != ","]
        if indices != list(range(comma)):
            return None
        return "syntactic.condition_last", f"{main[0].upper() + main[1:]} {condition[0].lower() + condition[1:]}?"

    def generate(self, question, choices=()):
        proposals, rejected = [], []
        # Quoted text, blanks and multiple questions need dedicated rules.
        if any(c in question for c in '\"“”_') or question.count("?") > 1:
            return [], [{"rule": "all", "reason": "quoted_blank_or_multiple_question"}]
        if not question.endswith("?"):
            return [], [{"rule": "all", "reason": "requires_complete_question"}]
        if not (re.search(r"\b(?:what|which|who|whom|whose|where|when|why|how)\b", question, re.I)
                or re.match(r"^(?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Would|Will|Should|Has|Have|Had|May|Must)\b", question)):
            return [], [{"rule": "all", "reason": "missing_interrogative_structure"}]
        for rule, (pattern, replacement, _) in RULES.items():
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
                phrase = doc[start:end].text
                rest = doc[end:].text
                if rest and any(t.pos_ in {"VERB", "AUX"} for t in doc[end:]):
                    proposals.append(("syntactic.choice_fronting",
                                      f"{phrase[0].upper() + phrase[1:]}, which{match.group(1) or ''} {rest}"))
        voice = self._voice(question)
        if voice:
            proposals.append(voice)
        for transformed in (self._active(question), self._function(question), self._condition(question)):
            if transformed:
                proposals.append(transformed)
        accepted, seen = [], set()
        for rule, text in proposals:
            reason = candidate_guard(question, text, choices)
            if reason:
                rejected.append({"rule": rule, "reason": reason})
            elif normalized(text) not in seen:
                seen.add(normalized(text))
                accepted.append({"id": digest([question, rule, text]), "family": rule.split(".")[0],
                                 "rule": rule, "text": text, "edits": edits(question, text),
                                 "status": "candidate", "checks": "explicit_rule_and_literal_checks"})
        return accepted, rejected
