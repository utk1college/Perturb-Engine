"""
Syntactic Perturbation Module
==============================
Part of the Custom Perturbation Engine for:
"Evaluating the Reliability of Large Language Models Under Input Perturbation"

Strategy: Active/passive voice transformation + sentence splitting/merging + clause
           reordering, all driven by spaCy dependency parsing.
Validation: Sentence-BERT cosine similarity gate + bidirectional NLI entailment.
Scoring: Perturbation Complexity Score (PCS) on the syntactic axis.

Dependencies:
    pip install sentence-transformers spacy transformers nltk lemminflect
    python -m spacy download en_core_web_sm
"""

import re
import copy
import warnings
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, field

import spacy
from spacy.tokens import Token, Span, Doc

# lemminflect provides English inflection (past participle, verb conjugation, etc.)
# It monkey-patches spaCy Token with ._.inflect() on import
try:
    import lemminflect
    _HAS_LEMMINFLECT = True
except ImportError:
    _HAS_LEMMINFLECT = False
    warnings.warn(
        "lemminflect not installed. Voice transformation quality will be reduced. "
        "Install with: pip install lemminflect"
    )


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class SyntacticTransformation:
    """Metadata about a single syntactic transformation applied."""
    transform_type: str    # 'voice_active_to_passive', 'voice_passive_to_active',
                           # 'clause_reorder', 'sentence_split', 'sentence_merge'
    description: str       # Human-readable description of the change
    original_structure: str  # Brief structural annotation
    new_structure: str       # Brief structural annotation after transform


@dataclass
class PerturbationResult:
    """A single validated perturbation output."""
    text: str
    strategy: str = "syntactic"
    pcs_score: float = 0.0
    semantic_similarity: float = 0.0
    nli_entailment: bool = False
    validated: bool = False
    transformations: List[Dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Tense / Auxiliary Helpers
# ---------------------------------------------------------------------------

# Mapping: (Tense, Number) → correct form of "be"
_BE_CONJUGATION = {
    ('past',   'sing'): 'was',
    ('past',   'plur'): 'were',
    ('present','sing'): 'is',
    ('present','plur'): 'are',
    ('future', 'sing'): 'will be',
    ('future', 'plur'): 'will be',
    ('modal',  'sing'): 'be',
    ('modal',  'plur'): 'be',
}

_MODAL_VERBS = frozenset({'will', 'would', 'could', 'should', 'may', 'might',
                           'shall', 'can', 'must'})


def _detect_tense(verb_token: Token) -> Tuple[str, str]:
    """
    Detect tense and number from a spaCy verb token and its auxiliaries.
    Returns: (tense, number) where tense ∈ {'past','present','future','modal'}
             and number ∈ {'sing','plur'}
    """
    morph = verb_token.morph
    tense = morph.get("Tense")
    number = morph.get("Number")

    # Check for modal or 'will' auxiliary
    auxiliaries = [child for child in verb_token.children if child.dep_ in ('aux', 'auxpass')]
    for aux in auxiliaries:
        if aux.text.lower() in _MODAL_VERBS:
            if aux.text.lower() == 'will':
                return ('future', 'sing' if number == ['Sing'] else 'plur')
            # For other modals, detect number from the subject
            subj_number = 'sing'
            for child in verb_token.children:
                if child.dep_ in ('nsubj', 'nsubjpass'):
                    subj_num = child.morph.get("Number")
                    if subj_num and 'Plur' in subj_num:
                        subj_number = 'plur'
            return ('modal', subj_number)

    t = 'present'
    if tense:
        t = 'past' if 'Past' in tense else 'present'

    n = 'sing'
    if number:
        n = 'plur' if 'Plur' in number else 'sing'

    return (t, n)


def _detect_aspect(verb_token: Token) -> str:
    """
    Detect verbal aspect: 'perfect', 'progressive', or 'simple'.
    """
    auxiliaries = [c for c in verb_token.children if c.dep_ in ('aux', 'auxpass')]
    aux_lemmas = {a.lemma_ for a in auxiliaries}
    if 'have' in aux_lemmas:
        return 'perfect'        # has/have/had + VBN
    if verb_token.tag_ == 'VBG':
        return 'progressive'    # is/are/was + VBG
    return 'simple'


def _get_past_participle(verb_token: Token) -> str:
    """Get the past participle form of a verb."""
    if _HAS_LEMMINFLECT:
        # lemminflect inflect to VBN (past participle)
        forms = verb_token._.inflect('VBN')
        if forms:
            return forms
    # Fallback: use spaCy lemma + simple heuristic
    lemma = verb_token.lemma_
    # Common irregular verbs
    _IRREGULARS = {
        'be': 'been', 'have': 'had', 'do': 'done', 'go': 'gone', 'see': 'seen',
        'take': 'taken', 'give': 'given', 'make': 'made', 'know': 'known',
        'come': 'come', 'find': 'found', 'get': 'gotten', 'say': 'said',
        'write': 'written', 'run': 'run', 'eat': 'eaten', 'drive': 'driven',
        'break': 'broken', 'speak': 'spoken', 'choose': 'chosen', 'begin': 'begun',
        'sing': 'sung', 'swim': 'swum', 'drink': 'drunk', 'ring': 'rung',
        'grow': 'grown', 'throw': 'thrown', 'blow': 'blown', 'show': 'shown',
        'draw': 'drawn', 'fly': 'flown', 'freeze': 'frozen', 'hide': 'hidden',
        'rise': 'risen', 'shake': 'shaken', 'steal': 'stolen', 'wear': 'worn',
        'conduct': 'conducted', 'describe': 'described', 'convert': 'converted',
        'store': 'stored', 'produce': 'produced', 'discover': 'discovered',
    }
    if lemma in _IRREGULARS:
        return _IRREGULARS[lemma]
    # Regular verbs: add -ed (with doubling/e-dropping rules)
    if lemma.endswith('e'):
        return lemma + 'd'
    # Consonant doubling — exclude letters that never double in English
    _NEVER_DOUBLE = frozenset('xwqk')
    if (len(lemma) > 2 and lemma[-1] not in 'aeiouwy'
            and lemma[-1] not in _NEVER_DOUBLE
            and lemma[-2] in 'aeiou' and lemma[-3] not in 'aeiou'):
        return lemma + lemma[-1] + 'ed'
    return lemma + 'ed'


def _get_base_form(verb_token: Token) -> str:
    """Get the base (infinitive) form of a verb."""
    if _HAS_LEMMINFLECT:
        forms = verb_token._.inflect('VB')
        if forms:
            return forms
    return verb_token.lemma_


def _conjugate_verb(verb_token: Token, tense: str, number: str) -> str:
    """Conjugate a verb to match the target tense and number."""
    if _HAS_LEMMINFLECT:
        if tense == 'past':
            tag = 'VBD'
        elif tense == 'present' and number == 'sing':
            tag = 'VBZ'
        elif tense == 'present':
            tag = 'VBP'
        else:
            tag = 'VB'
        forms = verb_token._.inflect(tag)
        if forms:
            return forms
    # Fallback
    return verb_token.lemma_


# ---------------------------------------------------------------------------
# Voice Detection
# ---------------------------------------------------------------------------

def _is_passive(doc: Doc) -> bool:
    """Check if the sentence is in passive voice."""
    for token in doc:
        if token.dep_ == 'nsubjpass':
            return True
        if token.dep_ == 'auxpass':
            return True
    return False


def _find_voice_components_active(doc: Doc) -> Optional[Dict]:
    """
    Extract active voice components: subject, verb, object, and auxiliaries.
    Returns None if the sentence doesn't have a clear SVO structure.
    """
    root = None
    for token in doc:
        if token.dep_ == 'ROOT' and token.pos_ == 'VERB':
            root = token
            break

    if root is None:
        return None

    # Find subject (nsubj)
    subject = None
    for child in root.children:
        if child.dep_ == 'nsubj':
            subject = child
            break

    # Find direct object (dobj)
    dobj = None
    for child in root.children:
        if child.dep_ == 'dobj':
            dobj = child
            break

    if subject is None or dobj is None:
        return None

    # Collect auxiliaries
    auxiliaries = [c for c in root.children if c.dep_ == 'aux']

    # Collect subject subtree and object subtree spans
    subj_span = doc[subject.left_edge.i: subject.right_edge.i + 1]
    obj_span = doc[dobj.left_edge.i: dobj.right_edge.i + 1]

    return {
        'root': root,
        'subject': subject,
        'subject_span': subj_span,
        'object': dobj,
        'object_span': obj_span,
        'auxiliaries': auxiliaries,
    }


def _find_voice_components_passive(doc: Doc) -> Optional[Dict]:
    """
    Extract passive voice components: subject(pass), verb, agent.
    Returns None if the sentence isn't clearly passive.
    """
    root = None
    for token in doc:
        if token.dep_ == 'ROOT' and token.pos_ in ('VERB', 'AUX'):
            root = token
            break

    if root is None:
        return None

    # Find passive subject
    nsubjpass = None
    for child in root.children:
        if child.dep_ == 'nsubjpass':
            nsubjpass = child
            break

    if nsubjpass is None:
        return None

    # Find auxpass (e.g., "was", "is", "were")
    auxpass = None
    for child in root.children:
        if child.dep_ == 'auxpass':
            auxpass = child
            break

    # Find agent ("by ...")
    agent = None
    for child in root.children:
        if child.dep_ == 'agent':
            # The actual agent noun is usually the pobj of "by"
            for grandchild in child.children:
                if grandchild.dep_ == 'pobj':
                    agent = grandchild
                    break
            break

    subj_span = doc[nsubjpass.left_edge.i: nsubjpass.right_edge.i + 1]
    agent_span = None
    if agent:
        agent_span = doc[agent.left_edge.i: agent.right_edge.i + 1]

    return {
        'root': root,
        'nsubjpass': nsubjpass,
        'nsubjpass_span': subj_span,
        'auxpass': auxpass,
        'agent': agent,
        'agent_span': agent_span,
    }


# ---------------------------------------------------------------------------
# Voice Transformation
# ---------------------------------------------------------------------------

def active_to_passive(doc: Doc, nlp) -> Optional[str]:
    """
    Transform an active voice sentence to passive voice.
    Handles simple, perfect, and progressive aspects.

    "The scientist conducted the experiment" →
    "The experiment was conducted by the scientist"

    "The scientist has conducted the experiment" →
    "The experiment has been conducted by the scientist"

    "The scientist is conducting the experiment" →
    "The experiment is being conducted by the scientist"
    """
    components = _find_voice_components_active(doc)
    if components is None:
        return None

    root = components['root']
    subj_span = components['subject_span']
    obj_span = components['object_span']
    auxiliaries = components['auxiliaries']

    # Detect tense and aspect
    tense, number = _detect_tense(root)
    aspect = _detect_aspect(root)

    # Determine number of the NEW subject (the old object)
    obj_morph = components['object'].morph
    obj_number_list = obj_morph.get("Number")
    new_subj_number = 'plur' if obj_number_list and 'Plur' in obj_number_list else 'sing'

    # Get past participle of the main verb
    past_participle = _get_past_participle(root)

    # Build the passive sentence
    # New subject = old object (capitalised)
    new_subject = obj_span.text
    if new_subject[0].islower():
        new_subject = new_subject[0].upper() + new_subject[1:]

    # Old subject becomes agent (lowercased)
    agent_text = subj_span.text
    first_subj_token = subj_span[0]
    if agent_text[0].isupper() and not first_subj_token.ent_type_:
        agent_text = agent_text[0].lower() + agent_text[1:]

    # Collect remaining parts of the sentence (prepositional phrases, adverbs, etc.)
    # that are NOT the subject, object, or auxiliaries
    used_indices = set()
    for t in subj_span:
        used_indices.add(t.i)
    for t in obj_span:
        used_indices.add(t.i)
    used_indices.add(root.i)
    for aux in auxiliaries:
        used_indices.add(aux.i)

    remaining_tokens = []
    for token in doc:
        if token.i not in used_indices and not token.is_punct:
            remaining_tokens.append(token.text)

    # Build the verb phrase based on aspect
    parts = [new_subject]

    # Check for modal auxiliaries first
    modal_prefix = ""
    for aux in auxiliaries:
        if aux.text.lower() in _MODAL_VERBS:
            modal_prefix = aux.text.lower()

    if modal_prefix:
        # Modal: "should be conducted"
        parts.append(f"{modal_prefix} be")
        parts.append(past_participle)
    elif aspect == 'perfect':
        # Perfect: "has/have/had been conducted"
        # Find the "have" auxiliary and preserve it
        have_aux = None
        for aux in auxiliaries:
            if aux.lemma_ == 'have':
                have_aux = aux
                break
        have_form = have_aux.text.lower() if have_aux else 'has'
        parts.append(f"{have_form} been")
        parts.append(past_participle)
    elif aspect == 'progressive':
        # Progressive: "is/are being conducted"
        be_form = _BE_CONJUGATION.get((tense, new_subj_number), 'is')
        parts.append(f"{be_form} being")
        parts.append(past_participle)
    else:
        # Simple: "was/is conducted"
        be_form = _BE_CONJUGATION.get((tense, new_subj_number), 'was')
        parts.append(be_form)
        parts.append(past_participle)

    # Add remaining parts (adverbs, prepositional phrases)
    if remaining_tokens:
        parts.extend(remaining_tokens)

    parts.append(f"by {agent_text}")

    # Detect sentence-ending punctuation
    end_punct = ""
    if doc[-1].is_punct:
        end_punct = doc[-1].text

    result = " ".join(parts)
    if end_punct:
        result = result.rstrip() + end_punct

    return result


def passive_to_active(doc: Doc, nlp) -> Optional[str]:
    """
    Transform a passive voice sentence to active voice.

    "The experiment was conducted by the scientist" →
    "The scientist conducted the experiment"
    """
    components = _find_voice_components_passive(doc)
    if components is None:
        return None

    # Must have an agent to convert to active
    if components['agent'] is None or components['agent_span'] is None:
        return None

    root = components['root']
    pass_subj_span = components['nsubjpass_span']
    agent_span = components['agent_span']
    auxpass = components['auxpass']

    # Detect tense from the auxpass (was/is/were/are)
    tense = 'present'
    number = 'sing'
    if auxpass:
        tense_morph = auxpass.morph.get("Tense")
        number_morph = auxpass.morph.get("Number")
        if tense_morph:
            tense = 'past' if 'Past' in tense_morph else 'present'
        if number_morph:
            number = 'plur' if 'Plur' in number_morph else 'sing'

    # Determine new subject number (from the agent)
    agent_number = components['agent'].morph.get("Number")
    new_number = 'plur' if agent_number and 'Plur' in agent_number else 'sing'

    # Conjugate the main verb for the new subject
    active_verb = _conjugate_verb(root, tense, new_number)

    # Build the active sentence
    new_subject = agent_span.text
    if new_subject[0].islower():
        new_subject = new_subject[0].upper() + new_subject[1:]

    new_object = pass_subj_span.text
    first_obj_token = pass_subj_span[0]
    if new_object[0].isupper() and not first_obj_token.ent_type_:
        new_object = new_object[0].lower() + new_object[1:]

    # Collect remaining tokens
    used_indices = set()
    for t in pass_subj_span:
        used_indices.add(t.i)
    for t in agent_span:
        used_indices.add(t.i)
    used_indices.add(root.i)
    if auxpass:
        used_indices.add(auxpass.i)
    # Remove "by" preposition
    for token in doc:
        if token.dep_ == 'agent' and token.text.lower() == 'by':
            used_indices.add(token.i)

    remaining_tokens = []
    for token in doc:
        if token.i not in used_indices and not token.is_punct:
            remaining_tokens.append(token.text)

    # Check for other auxiliaries (modals, etc.)
    other_aux = [c for c in root.children if c.dep_ == 'aux' and c.i not in used_indices]

    parts = [new_subject]
    for aux in other_aux:
        parts.append(aux.text)
    parts.append(active_verb)
    parts.append(new_object)

    if remaining_tokens:
        parts.extend(remaining_tokens)

    end_punct = ""
    if doc[-1].is_punct:
        end_punct = doc[-1].text

    result = " ".join(parts)
    if end_punct:
        result = result.rstrip() + end_punct

    return result


# ---------------------------------------------------------------------------
# Sentence Splitting
# ---------------------------------------------------------------------------

def split_at_conjunction(doc: Doc) -> Optional[List[str]]:
    """
    Split a compound sentence at coordinating conjunctions (and, but, or)
    that connect independent clauses (conj dependency).

    "The scientist conducted an experiment and published the results." →
    ["The scientist conducted an experiment.",
     "The scientist published the results."]
    """
    root = None
    for token in doc:
        if token.dep_ == 'ROOT':
            root = token
            break

    if root is None:
        return None

    # Find conjuncts of the root verb
    conjuncts = [child for child in root.children if child.dep_ == 'conj']
    if not conjuncts:
        return None

    # Find the subject of the root
    root_subject = None
    for child in root.children:
        if child.dep_ in ('nsubj', 'nsubjpass'):
            root_subject = child
            break

    if root_subject is None:
        return None

    root_subj_text = doc[root_subject.left_edge.i: root_subject.right_edge.i + 1].text

    # Detect ending punctuation
    end_punct = "."
    if doc[-1].is_punct:
        end_punct = doc[-1].text

    results = []

    # Build the first clause (root clause)
    # Collect tokens belonging to the root clause (before the conjunction)
    conj_positions = set()
    for conj_tok in conjuncts:
        conj_positions.add(conj_tok.i)
        # Mark the coordinating conjunction (cc) and all tokens in conj subtree
        for desc in conj_tok.subtree:
            conj_positions.add(desc.i)
        # Also mark the cc token
        for child in root.children:
            if child.dep_ == 'cc':
                conj_positions.add(child.i)

    first_clause_tokens = []
    for token in doc:
        if token.i not in conj_positions and not (token.is_punct and token.i == len(doc) - 1):
            first_clause_tokens.append(token.text_with_ws)

    first_clause = "".join(first_clause_tokens).strip()
    if first_clause and not first_clause[-1] in '.!?':
        first_clause += end_punct
    results.append(first_clause)

    # Build subsequent clauses (one per conjunct)
    for conj_tok in conjuncts:
        # Check if the conjunct has its own subject
        conj_has_subject = any(c.dep_ in ('nsubj', 'nsubjpass') for c in conj_tok.children)

        # Collect the conjunct's subtree
        conj_subtree = list(conj_tok.subtree)
        conj_subtree.sort(key=lambda t: t.i)

        # Filter out cc tokens from the subtree
        clause_tokens = [t.text_with_ws for t in conj_subtree if t.dep_ != 'cc']
        clause_text = "".join(clause_tokens).strip()

        # If no explicit subject, prepend the root's subject
        if not conj_has_subject and root_subj_text:
            clause_text = root_subj_text + " " + clause_text

        # Capitalise first letter
        if clause_text and clause_text[0].islower():
            clause_text = clause_text[0].upper() + clause_text[1:]

        if clause_text and not clause_text[-1] in '.!?':
            clause_text += end_punct

        results.append(clause_text)

    # Only return if we got meaningful splits
    if len(results) >= 2 and all(len(r.split()) >= 3 for r in results):
        return results

    return None


# ---------------------------------------------------------------------------
# Clause Reordering
# ---------------------------------------------------------------------------

def reorder_clauses(doc: Doc) -> Optional[str]:
    """
    Reorder subordinate clauses (advcl, relcl) relative to the main clause.

    "Although the test failed, the scientist continued." →
    "The scientist continued although the test failed."

    "The scientist, who was experienced, conducted the experiment." →
    Moves relative clauses to end or beginning.
    """
    root = None
    for token in doc:
        if token.dep_ == 'ROOT':
            root = token
            break

    if root is None:
        return None

    # Look for adverbial clauses (advcl)
    advcl = None
    for child in root.children:
        if child.dep_ == 'advcl':
            advcl = child
            break

    if advcl is None:
        return None

    # Find the subordinating conjunction (mark)
    mark = None
    for child in advcl.children:
        if child.dep_ == 'mark':
            mark = child
            break

    # Get the advcl subtree span
    advcl_subtree = sorted(list(advcl.subtree), key=lambda t: t.i)
    # Include the mark if it exists
    if mark and mark not in advcl_subtree:
        advcl_subtree.insert(0, mark)
    advcl_subtree.sort(key=lambda t: t.i)

    advcl_indices = set(t.i for t in advcl_subtree)

    # Detect ending punctuation
    end_punct = "."
    if doc[-1].is_punct:
        end_punct = doc[-1].text

    # Determine current position of the advcl: before or after the main clause
    advcl_start = min(t.i for t in advcl_subtree)
    main_clause_start = min(
        t.i for t in doc
        if t.i not in advcl_indices and not t.is_punct and not t.is_space
    ) if any(t.i not in advcl_indices and not t.is_punct for t in doc) else 0

    # Build main clause tokens (everything NOT in the advcl)
    main_tokens = []
    for token in doc:
        if token.i not in advcl_indices and not (token.is_punct and token.i == len(doc) - 1):
            # Skip commas that were part of the clause boundary
            if token.text == ',' and (token.i == min(advcl_indices) - 1
                                       or token.i == max(advcl_indices) + 1):
                continue
            main_tokens.append(token.text)

    # Build advcl text
    advcl_text = " ".join(t.text for t in advcl_subtree)

    main_text = " ".join(main_tokens).strip()

    # Remove leading/trailing commas
    main_text = main_text.strip(',').strip()

    if advcl_start < main_clause_start:
        # advcl is currently at the beginning → move to end
        # Capitalise main clause
        if main_text and main_text[0].islower():
            main_text = main_text[0].upper() + main_text[1:]
        # Lowercase the subordinate clause
        if advcl_text and advcl_text[0].isupper():
            # Only lowercase if it's not a proper noun
            first_token = advcl_subtree[0]
            if not first_token.ent_type_:
                advcl_text = advcl_text[0].lower() + advcl_text[1:]
        result = f"{main_text} {advcl_text}{end_punct}"
    else:
        # advcl is currently at the end → move to beginning
        # Capitalise the subordinate clause
        if advcl_text and advcl_text[0].islower():
            advcl_text = advcl_text[0].upper() + advcl_text[1:]
        # Lowercase main clause
        if main_text and main_text[0].isupper():
            first_main_token = None
            for token in doc:
                if token.i not in advcl_indices and not token.is_punct:
                    first_main_token = token
                    break
            if first_main_token and not first_main_token.ent_type_:
                main_text = main_text[0].lower() + main_text[1:]
        result = f"{advcl_text}, {main_text}{end_punct}"

    return result


# ---------------------------------------------------------------------------
# Syntactic Depth Measurement (for PCS)
# ---------------------------------------------------------------------------

def _tree_depth(doc: Doc) -> int:
    """Compute the maximum depth of the dependency parse tree."""
    def _depth(token, current=0):
        children = list(token.children)
        if not children:
            return current
        return max(_depth(child, current + 1) for child in children)

    root = None
    for token in doc:
        if token.dep_ == 'ROOT':
            root = token
            break

    if root is None:
        return 0
    return _depth(root)


# ---------------------------------------------------------------------------
# Perturbation Complexity Score (PCS) — Syntactic Axis
# ---------------------------------------------------------------------------

def compute_pcs_syntactic(
    semantic_similarity: float,
    depth_change: int,
    voice_changed: bool,
    structure_changed: bool,
) -> float:
    """
    Perturbation Complexity Score — syntactic axis.

    PCS_syn = w1 * semantic_distance + w2 * normalised_depth_change
              + w3 * voice_flip + w4 * structural_change

    Weights: w1=0.3, w2=0.25, w3=0.25, w4=0.2
    Range: [0, 1]
    """
    w1, w2, w3, w4 = 0.3, 0.25, 0.25, 0.2

    semantic_distance = 1.0 - semantic_similarity
    # Normalise depth change to [0, 1] — cap at 5 levels
    norm_depth_change = min(abs(depth_change) / 5.0, 1.0)
    voice_flip = 1.0 if voice_changed else 0.0
    struct_change = 1.0 if structure_changed else 0.0

    pcs = w1 * semantic_distance + w2 * norm_depth_change + w3 * voice_flip + w4 * struct_change
    return round(min(max(pcs, 0.0), 1.0), 4)


# ---------------------------------------------------------------------------
# Main Engine Class
# ---------------------------------------------------------------------------

class SyntacticPerturbationEngine:
    """
    Generates syntactic perturbations via voice transformation, sentence
    splitting, and clause reordering using spaCy dependency parsing.

    Usage:
        engine = SyntacticPerturbationEngine()
        results = engine.perturb("The scientist conducted the experiment.")
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        sbert_model: str = "all-MiniLM-L6-v2",
        nli_model: str = "cross-encoder/nli-deberta-v3-base",
        similarity_threshold: float = 0.85,
        device: Optional[str] = None,
    ):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.similarity_threshold = similarity_threshold

        print("🔄 Loading spaCy model...")
        self.nlp = spacy.load(spacy_model)

        print("🔄 Loading Sentence-BERT model...")
        from sentence_transformers import SentenceTransformer
        self.sbert = SentenceTransformer(sbert_model, device=self.device)

        print("🔄 Loading NLI cross-encoder...")
        from sentence_transformers import CrossEncoder
        self.nli = CrossEncoder(nli_model, device=self.device)

        # Label mapping — dynamically loaded from model config if available
        if hasattr(self.nli.model, 'config') and hasattr(self.nli.model.config, 'id2label'):
            self.nli_labels = [self.nli.model.config.id2label[i]
                               for i in range(len(self.nli.model.config.id2label))]
        else:
            self.nli_labels = ['contradiction', 'entailment', 'neutral']

        print(f"✅ Syntactic Perturbation Engine ready (device: {self.device})")

    # -------------------------------------------------------------------
    # Validation (same pipeline as lexical module)
    # -------------------------------------------------------------------

    def compute_similarity(self, original: str, perturbed: str) -> float:
        from sentence_transformers import util
        embeddings = self.sbert.encode([original, perturbed], convert_to_tensor=True)
        return round(util.cos_sim(embeddings[0], embeddings[1]).item(), 4)

    def check_nli_entailment(self, original: str, perturbed: str) -> bool:
        pairs = [(original, perturbed), (perturbed, original)]
        scores = self.nli.predict(pairs)
        for score_set in scores:
            if self.nli_labels[score_set.argmax()] != 'entailment':
                return False
        return True

    def validate(self, original: str, perturbed: str) -> Tuple[bool, float, bool]:
        sim = self.compute_similarity(original, perturbed)
        if sim < self.similarity_threshold:
            return False, sim, False
        nli_pass = self.check_nli_entailment(original, perturbed)
        return nli_pass, sim, nli_pass

    # -------------------------------------------------------------------
    # Generate All Candidate Transformations
    # -------------------------------------------------------------------

    def _generate_candidates(self, sentence: str) -> List[Tuple[str, SyntacticTransformation]]:
        """
        Apply all applicable syntactic transformations and return
        (perturbed_text, transformation_metadata) pairs.
        """
        doc = self.nlp(sentence)
        candidates = []

        # 1. Voice transformation
        if _is_passive(doc):
            result = passive_to_active(doc, self.nlp)
            if result:
                candidates.append((result, SyntacticTransformation(
                    transform_type='voice_passive_to_active',
                    description='Converted passive voice to active voice',
                    original_structure='passive (S was V-ed by A)',
                    new_structure='active (A V-ed S)',
                )))
        else:
            result = active_to_passive(doc, self.nlp)
            if result:
                candidates.append((result, SyntacticTransformation(
                    transform_type='voice_active_to_passive',
                    description='Converted active voice to passive voice',
                    original_structure='active (S V O)',
                    new_structure='passive (O was V-ed by S)',
                )))

        # 2. Sentence splitting
        split_result = split_at_conjunction(doc)
        if split_result:
            merged_text = " ".join(split_result)
            candidates.append((merged_text, SyntacticTransformation(
                transform_type='sentence_split',
                description=f'Split compound sentence into {len(split_result)} clauses',
                original_structure='compound (clause CC clause)',
                new_structure=f'{len(split_result)} independent sentences',
            )))

        # 3. Clause reordering
        reorder_result = reorder_clauses(doc)
        if reorder_result:
            # Detect advcl position using the same logic as reorder_clauses
            advcl_token = None
            for t in doc:
                if t.dep_ == 'advcl':
                    advcl_token = t
                    break
            advcl_first = False
            if advcl_token:
                advcl_start = min(t.i for t in advcl_token.subtree)
                main_start = min(
                    t.i for t in doc
                    if t.i not in set(st.i for st in advcl_token.subtree)
                    and not t.is_punct and not t.is_space
                ) if any(t.i not in set(st.i for st in advcl_token.subtree) and not t.is_punct for t in doc) else 0
                advcl_first = advcl_start < main_start
            candidates.append((reorder_result, SyntacticTransformation(
                transform_type='clause_reorder',
                description='Reordered subordinate/main clause positions',
                original_structure='advcl + main' if advcl_first else 'main + advcl',
                new_structure='main + advcl' if advcl_first else 'advcl + main',
            )))

        return candidates

    # -------------------------------------------------------------------
    # Main Entry Point
    # -------------------------------------------------------------------

    def perturb(
        self,
        sentence: str,
        n: int = 5,
        run_validation: bool = True,
        only_validated: bool = True,
    ) -> List[PerturbationResult]:
        """
        Generate syntactic perturbations of the input sentence.

        Unlike lexical perturbation (which is stochastic), syntactic transformations
        are more deterministic — each applicable rule produces one output.
        We apply all applicable rules and validate each.

        Args:
            sentence: Original input.
            n: Max perturbations to return.
            run_validation: Run SBERT+NLI validation pipeline.
            only_validated: If True, only count validated results toward n.

        Returns:
            List of PerturbationResult objects.
        """
        original_doc = self.nlp(sentence)
        original_depth = _tree_depth(original_doc)

        candidates = self._generate_candidates(sentence)

        if not candidates:
            warnings.warn(f"No syntactic transformations applicable to: '{sentence}'")
            return []

        results = []
        seen_texts: Set[str] = set()

        for perturbed_text, transform in candidates:
            if len(results) >= n:
                break

            # Skip duplicates
            if perturbed_text in seen_texts or perturbed_text == sentence:
                continue
            seen_texts.add(perturbed_text)

            # Compute tree depth change
            perturbed_doc = self.nlp(perturbed_text)
            new_depth = _tree_depth(perturbed_doc)
            depth_change = new_depth - original_depth

            # Determine transformation flags
            voice_changed = 'voice' in transform.transform_type
            structure_changed = transform.transform_type in ('sentence_split', 'clause_reorder')

            # Validate
            if run_validation:
                is_valid, sim_score, nli_pass = self.validate(sentence, perturbed_text)
            else:
                sim_score = self.compute_similarity(sentence, perturbed_text)
                nli_pass = False
                is_valid = sim_score >= self.similarity_threshold

            pcs = compute_pcs_syntactic(
                semantic_similarity=sim_score,
                depth_change=depth_change,
                voice_changed=voice_changed,
                structure_changed=structure_changed,
            )

            result = PerturbationResult(
                text=perturbed_text,
                strategy="syntactic",
                pcs_score=pcs,
                semantic_similarity=sim_score,
                nli_entailment=nli_pass,
                validated=is_valid,
                transformations=[{
                    'type': transform.transform_type,
                    'description': transform.description,
                    'original_structure': transform.original_structure,
                    'new_structure': transform.new_structure,
                    'depth_change': depth_change,
                }],
            )
            # Only count validated results toward n when only_validated is True
            if not only_validated or is_valid:
                results.append(result)

        return results

    # -------------------------------------------------------------------
    # Structured JSON Output
    # -------------------------------------------------------------------

    def perturb_to_json(self, sentence: str, n: int = 5, **kwargs) -> Dict:
        results = self.perturb(sentence, n=n, **kwargs)
        return {
            "original": sentence,
            "perturbations": [
                {
                    "text": r.text,
                    "strategy": r.strategy,
                    "pcs_score": r.pcs_score,
                    "semantic_similarity": r.semantic_similarity,
                    "nli_entailment": r.nli_entailment,
                    "validated": r.validated,
                    "transformations": r.transformations,
                }
                for r in results
            ],
        }


# ---------------------------------------------------------------------------
# Quick Test
# ---------------------------------------------------------------------------

def quick_test():
    import json

    engine = SyntacticPerturbationEngine()

    test_sentences = [
        # Active voice (SVO) — should transform to passive
        "The scientist conducted the experiment in the laboratory.",
        # Passive voice — should transform to active
        "The experiment was conducted by the scientist.",
        # Perfect aspect — should preserve "has been"
        "The scientist has conducted the experiment.",
        # Progressive aspect — should preserve "is being"
        "The scientist is conducting the experiment.",
        # Compound sentence — should split
        "Darwin proposed natural selection and Wallace independently discovered it.",
        # Complex sentence with subordinate clause — should reorder
        "Although the results were inconclusive, the team published the paper.",
        # MMLU-style (may not transform, demonstrating graceful handling)
        "What is the capital of France?",
        # Another active voice example
        "Mitochondria produce energy for the cell.",
    ]

    for sent in test_sentences:
        print(f"\n{'='*70}")
        output = engine.perturb_to_json(sent, n=5, run_validation=True)
        print(json.dumps(output, indent=2))
        valid = [p for p in output['perturbations'] if p['validated']]
        print(f"\n✅ {len(valid)}/{len(output['perturbations'])} passed validation")


if __name__ == "__main__":
    quick_test()
