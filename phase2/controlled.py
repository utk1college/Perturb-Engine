"""Phase-2-only syntax rules. Preserve untouched sentences and literal notation.

No legacy voice conversion or splitting is called here. Set-restriction fronting
and complete adverbial-clause movement are deliberately narrower than Phase 1.
"""
import re
from collections import Counter

VERSION = 'controlled-syntax-v2'
WH = re.compile(r'^Which of (the following|these|those)\b', re.I)
OPEN_SLOT = re.compile(r'\b(?:is|are|was|were|be|been|being|would|could|should|must|will|can|may|might|to|of|in|on|at|from|by|for|with|between|than|its|their|the|a|an|that|because)\s*[:.,?]?$', re.I)
MATH = re.compile(r'\$\$.*?\$\$|(?<!\\)\$(?:\\.|[^$])*?(?<!\\)\$|\\\(.*?\\\)|\\\[.*?\\\]', re.S)


def signature(text):
    # Operators and punctuation inside math are compared verbatim separately.
    return Counter(re.findall(r"[\w]+(?:['’][\w]+)?|[-+]?\d+(?:\.\d+)?", text.casefold()))


def structural_guard(original, variant):
    if original == variant or signature(original) != signature(variant):
        return False
    if Counter(MATH.findall(original)) != Counter(MATH.findall(variant)):
        return False
    numeric = r'(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?'
    if Counter(re.findall(numeric, original)) != Counter(re.findall(numeric, variant)):
        return False
    if original.count('?') != variant.count('?'):
        return False
    if re.search(r'[,;]\s*[.!?]|[!?]\s*[,;]', variant):
        return False
    # Protected notation outside LaTeX (arrows, exponents, scientific symbols).
    protected = r'(?:<[-=]+|[-=]+>|[→←↔≤≥≠±×÷]|\^\s*[+-]?\w+)'
    return Counter(re.findall(protected, original)) == Counter(re.findall(protected, variant))


def source_issue(record, max_chars=1800):
    text = record['question']
    if len(text) > max_chars:
        return 'question_exceeds_predeclared_character_cap'
    choices = record['choices']
    if len({c.strip().casefold() for c in choices}) != 4:
        return 'duplicate_answer_choices'
    # Text-only source has no image/table attachment to resolve these references.
    if re.search(r'\b(?:pedigree|diagram|figure)\b|\b(?:table|graph)\s+(?:above|below)|\b(?:shown|illustrated|depicted)\s+(?:above|below)', text, re.I):
        return 'unavailable_visual_context'
    return None


def lower_start(text, token):
    return text if token.pos_ == 'PROPN' or re.match(r'^I\b', text) else text[0].lower() + text[1:]


def candidates(doc):
    text = doc.text
    output = []
    for sent in doc.sents:
        raw = sent.text
        if not raw or raw[-1] not in '.?' or OPEN_SLOT.search(raw):
            continue  # Never rearrange an incomplete answer-completion stem.
        prefix, suffix = text[:sent.start_char], text[sent.end_char:]
        match = WH.match(raw)
        if match and raw.endswith('?'):
            # Which of the following X...? -> Of the following, which X...?
            tail = raw[match.end():]
            moved = match.group(1)
            variant = prefix + f'Of {moved}, which{tail}' + suffix
            if structural_guard(text, variant):
                output.append((variant, 'wh_restriction_fronting'))
        root = sent.root
        if root.pos_ not in ('VERB', 'AUX'):
            continue
        for clause in root.children:
            if clause.dep_ != 'advcl' or clause.pos_ not in ('VERB', 'AUX'):
                continue
            children = list(clause.children)
            marks = [c for c in children if c.dep_ == 'mark']
            if len(marks) != 1 or marks[0].text.lower() not in ('if', 'when', 'because', 'although'):
                continue
            if not any(c.dep_ in ('nsubj', 'nsubjpass') for c in children):
                continue
            if not any(c.dep_ in ('nsubj', 'nsubjpass') for c in root.children):
                continue
            span = sorted(clause.subtree, key=lambda t: t.i)
            if [t.i for t in span] != list(range(span[0].i, span[-1].i + 1)):
                continue
            start = span[0].idx - sent.start_char
            end = span[-1].idx + len(span[-1]) - sent.start_char
            part = raw[start:end].strip(' ,.?')
            if OPEN_SLOT.search(part):
                continue
            terminal = raw[-1]
            if start == 0:
                rest = raw[end:].strip(' ,.?')
                if not rest or OPEN_SLOT.search(rest):
                    continue
                changed = rest[0].upper() + rest[1:] + ' ' + lower_start(part, span[0]) + terminal
            elif not raw[end:-1].strip(' ,'):
                rest = raw[:start].strip(' ,')
                if not rest or OPEN_SLOT.search(rest):
                    continue
                changed = part[0].upper() + part[1:] + ', ' + lower_start(rest, sent[0]) + terminal
            else:
                continue  # Embedded clauses are not moved across other material.
            variant = prefix + changed + suffix
            if structural_guard(text, variant):
                output.append((variant, 'complete_adverbial_movement'))
    return list(dict.fromkeys(output))
