"""Deterministic structural candidates. No generator, judge, or model scores.

Strength describes edit structure, never an established accuracy effect.
Every accepted candidate still needs equivalence review.
"""
import re
from functools import lru_cache
from collections import Counter

from .common import digest, normalized
from .engine import Engine, PRONOUNS, SCOPE, candidate_guard, edits

# Whole academic constructions only: no isolated WordNet sense substitution.
# The matched text is excluded when it overlaps any answer option, a named
# entity, or a quoted expression. Domain terms outside these spans stay intact.
PHRASES = (
    ("causal_attribution", r"\bas a consequence of\b", "because of"),
    ("causal_result", r"\bas a result of\b", "because of"),
    ("purpose_expansion", r"\bin order to\b", "for the purpose of", "gerund"),
    ("absence", r"\bin the absence of\b", "without"),
    ("duration", r"\bthroughout the entire\b", "throughout the"),
    ("temporal_precedence", r"\bprior to\b", "before"),
    ("temporal_succession", r"\bsubsequent to\b", "after"),
    ("concurrent", r"\bat the same time as\b", "simultaneously with"),
    ("text_evidence", r"\baccording to the (passage|text|article)\b", r"on the basis of the \1"),
    ("text_inference", r"\bcan be inferred from the (passage|text|article)\b", r"can be deduced from the \1"),
    ("author_intention", r"\bthe author's primary purpose\b", "the author's main aim"),
    ("central_claim", r"\bthe central claim of the (passage|text|article)\b", r"the main assertion of the \1"),
    ("explicit_naming", r"\bis known as\b", "is referred to as"),
    ("explicit_composition", r"\bconsists entirely of\b", "is composed entirely of"),
)
# Only unambiguous monotransitive event predicates. The original engine's
# question voice rules stay available with their participant round-trip check.
FACT_VERBS = frozenset("absorb carry cause control form measure produce release transport heat cool dissolve destroy detect record observe collect contain cover surround support block".split())
STRUCTURAL = {"syntactic.subject_passive", "syntactic.object_passive",
              "syntactic.passive_to_active", "syntactic.condition_last",
              "syntactic.comparison_inverse", "syntactic.independent_fact_order"}


def protected(text):
    return Counter(re.findall(r"\d+(?:[.,]\d+)*|[+−*/=<>≤≥%°]|\b(?:not|never|no|except|only|all|every|each|any|some|both|either|neither|most|least|more|less|before|after|if|unless|may|might|can|could|must|should|will|would)\b", text.casefold()))


class StrongEngine(Engine):
    def __init__(self):
        super().__init__()
        # The same stem is inspected by multiple structural rules. Reuse its
        # immutable parse rather than invoking the parser repeatedly.
        self.nlp = lru_cache(maxsize=256)(self.nlp)
        self.environment.update({"engine": "strong-rules-v1", "max_steps": 3,
                                 "selection": "structural tiers then edit distance; no predictions"})

    def _phrases(self, question, choices):
        # Quotes and technical symbolic/blank questions require dedicated rules.
        if any(c in question for c in '\"“”_'):
            return []
        doc = self.nlp(question)
        proposals = []
        for spec in PHRASES:
            name, pattern, replacement = spec[:3]
            for match in re.finditer(pattern, question, re.I):
                span = doc.char_span(match.start(), match.end())
                if span is None or any(t.pos_ == "PROPN" for t in span):
                    continue
                if any(normalized(c) and normalized(c) in normalized(match[0]) for c in choices):
                    continue
                end = match.end()
                value = match.expand(replacement)
                if len(spec) == 4:
                    following = next((t for t in doc if t.idx > match.end()), None)
                    if following is None or following.tag_ != "VB" or following.dep_ != "advcl":
                        continue
                    inflected = following._.inflect("VBG")
                    if not inflected:
                        continue
                    end = following.idx + len(following)
                    value += " " + inflected
                if match[0][0].isupper():
                    value = value[0].upper() + value[1:]
                proposals.append(("lexical.academic_" + name, question[:match.start()] + value + question[end:]))
        return proposals

    def _fact_voice(self, question):
        """Passivize one complete simple declarative fact; preserve question."""
        if any(c in question for c in '\"“”_;:()'):
            return []
        doc = self.nlp(question)
        output = []
        for sentence in doc.sents:
            tokens = list(sentence)
            if not tokens or tokens[-1].text != ".":
                continue
            root = sentence.root
            if root.lemma_ not in FACT_VERBS or root.tag_ not in {"VBP", "VBZ", "VBD"}:
                continue
            if set(normalized(sentence.text).split()) & (SCOPE | PRONOUNS):
                continue
            subjects = [t for t in root.children if t.dep_ == "nsubj"]
            objects = [t for t in root.children if t.dep_ == "dobj"]
            if len(subjects) != 1 or len(objects) != 1:
                continue
            actor, patient = subjects[0], objects[0]
            phrases = [list(t.subtree) for t in (actor, patient)]
            if any(t.pos_ not in {"NOUN", "PROPN"} for t in (actor, patient)):
                continue
            if any(t != head and t.dep_ not in {"det", "amod", "compound", "nummod"}
                   for head, group in zip((actor, patient), phrases) for t in group):
                continue
            used = {t.i for group in phrases for t in group} | {root.i, tokens[-1].i}
            if used != {t.i for t in tokens}:
                continue
            a, p = [doc[g[0].i:g[-1].i + 1].text for g in phrases]
            # Do not lowercase a proper name; common noun sentence subjects
            # without a determiner are skipped to avoid name ambiguities.
            if phrases[0][0].text in {"The", "A", "An"}:
                a = a[0].lower() + a[1:]
            elif phrases[0][0].pos_ != "PROPN":
                continue
            participle = root._.inflect("VBN")
            if not participle:
                continue
            plural = "Plur" in patient.morph.get("Number")
            be = ("were" if plural else "was") if root.tag_ == "VBD" else ("are" if plural else "is")
            target = f"{p[0].upper() + p[1:]} {be} {participle} by {a}."
            source_roles, target_roles = self._roles(sentence.text), self._roles(target)
            if not source_roles or source_roles != target_roles:
                continue
            output.append(("syntactic.fact_passive", question[:sentence.start_char] + target + question[sentence.end_char:]))
        return output

    def _steps(self, question, choices):
        proposals, rejected = super().propose(question)
        if any(r["rule"] == "all" for r in rejected):
            return [], rejected
        accepted, failures = super().check(question, proposals, choices)
        extra = self._phrases(question, choices) + self._fact_voice(question) + self._clause_movement(question)
        checked, extra_failures = super().check(question, extra, choices)
        return accepted + checked, rejected + failures + extra_failures

    def _clause_movement(self, question):
        """Move an entire initial subordinate clause, never its contents.

        Require an explicit subject in each clause and no referring pronouns,
        nested subordinate clauses, coordination, quotes or parentheticals.
        """
        if not re.match(r"^(Although|Because|Before|After|While)\b", question) or question.count(",") != 1 or not question.endswith("?"):
            return []
        if any(c in question for c in '\"“”_;:()') or set(normalized(question).split()) & PRONOUNS:
            return []
        front, main = question[:-1].split(",")
        main = main.strip()
        if not re.match(r"^(what|which|how|why|where)\b", main):
            return []
        doc = self.nlp(question)
        if len(list(doc.sents)) != 1 or any(t.dep_ in {"conj", "relcl", "ccomp"} for t in doc):
            return []
        clauses = [t for t in doc if t.dep_ == "advcl"]
        comma = next(t.i for t in doc if t.text == ",")
        if len(clauses) != 1 or not any(t.dep_ == "mark" and t.i == 0 for t in clauses[0].children):
            return []
        if [t.i for t in clauses[0].subtree if t.text != ","] != list(range(comma)):
            return []
        if not all(any(c.dep_ in {"nsubj", "nsubjpass"} for c in head.children) for head in (clauses[0], doc[:].root)):
            return []
        target = main[0].upper() + main[1:] + " " + front[0].lower() + front[1:] + "?"
        return [("syntactic.subordinate_last", target)]

    def generate(self, question, choices=()):
        first, rejected = self._steps(question, choices)
        # Reference candidates remain available but cannot be selected as the
        # strong pair. Compositions never mix lexical and syntactic families.
        result = []
        seen = set()
        for family in ("lexical", "syntactic"):
            frontier = [(question, [], [])]
            for depth in range(3):
                following = []
                for current, path, trace in frontier:
                    candidates = first if not path else self._steps(current, choices)[0]
                    for variant in candidates:
                        rule, target = variant["rule"], variant["text"]
                        if variant["family"] != family or (rule in path and rule != "syntactic.fact_passive") or variant["collection"] == "shallow_control":
                            continue
                        key = (family, normalized(target))
                        if key in seen or normalized(target) == normalized(question):
                            continue
                        # Validate against the original too, not merely the last
                        # step. Terminal embedding is the only ? -> . exception.
                        guard_target = target[:-1] + "?" if target.endswith(".") and question.endswith("?") else target
                        reason = candidate_guard(question, guard_target, choices)
                        # Temporal synonym replacements are individually audited
                        # lexical rules; syntax must retain all scope markers.
                        if not reason and family == "syntactic" and protected(question) != protected(target):
                            reason = "scope_marker_changed"
                        if reason:
                            rejected.append({"rule": rule, "reason": reason})
                            continue
                        seen.add(key)
                        new_path = path + [rule]
                        new_trace = trace + [{"rule": rule, "before": current, "after": target}]
                        structural = any(r in STRUCTURAL or r in {"syntactic.fact_passive", "syntactic.subordinate_last"} for r in new_path)
                        strong = (len(new_path) >= 2) if family == "lexical" else structural
                        item = {**variant, "id": digest(["strong-v1", question, new_path, target]),
                                "rule": family + ".composed" if len(new_path) > 1 else rule,
                                "edits": edits(question, target), "steps": new_trace,
                                "strength": "composed" if len(new_path) > 1 else "structural" if structural else "reference",
                                "collection": "primary_candidate" if strong else "reference_control",
                                "review_required": True}
                        result.append(item)
                        if not target.endswith("."):
                            following.append((target, new_path, new_trace))
                # Bounded deterministic search, unrelated to model behaviour.
                following.sort(key=lambda state: (-len(edits(question, state[0])), digest(state[1:])))
                frontier = following[:8]
        # Promote only the strongest eligible candidate per family; build.selected
        # will therefore not randomly choose a weaker single-step alternative.
        for family in ("lexical", "syntactic"):
            eligible = [v for v in result if v["family"] == family and v["collection"] == "primary_candidate"]
            eligible.sort(key=lambda v: (-len(v["steps"]), -sum(len(e["before"]) + len(e["after"]) for e in v["edits"]), v["id"]))
            for v in eligible[1:]:
                v["collection"] = "reference_control"
        return result, rejected
