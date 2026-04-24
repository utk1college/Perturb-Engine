"""
Lexical Perturbation Module
============================
Part of the Custom Perturbation Engine for:
"Evaluating the Reliability of Large Language Models Under Input Perturbation"

Strategy: Synonym substitution with register/intensity control using WordNet.
Validation: Sentence-BERT cosine similarity gate + bidirectional NLI entailment.
Scoring: Perturbation Complexity Score (PCS) on the lexical axis.

Dependencies:
    pip install sentence-transformers spacy transformers nltk datasets
    python -m spacy download en_core_web_sm
"""

import random
import warnings
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, field

import nltk
import spacy
from nltk.corpus import wordnet as wn

# ---------------------------------------------------------------------------
# Ensure required NLTK data is available
# ---------------------------------------------------------------------------
for _pkg in ['wordnet', 'omw-1.4', 'averaged_perceptron_tagger',
             'averaged_perceptron_tagger_eng', 'punkt', 'punkt_tab']:
    nltk.download(_pkg, quiet=True)

# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class SynonymCandidate:
    """A single synonym candidate with metadata."""
    original_word: str
    synonym: str
    pos: str                    # Universal POS tag
    synset_name: str            # WordNet synset key
    similarity: float           # Wu-Palmer similarity to original synset
    register: str               # 'formal', 'neutral', 'informal'
    intensity_delta: float      # How much intensity shifts (-1 to +1)


@dataclass
class PerturbationResult:
    """A single validated perturbation output."""
    text: str
    strategy: str = "lexical"
    pcs_score: float = 0.0
    semantic_similarity: float = 0.0
    nli_entailment: bool = False
    validated: bool = False
    substitutions: List[Dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# POS Mapping: spaCy Universal POS → WordNet POS
# ---------------------------------------------------------------------------

_SPACY_TO_WN_POS = {
    'NOUN': wn.NOUN,       # 'n'
    'VERB': wn.VERB,       # 'v'
    'ADJ':  wn.ADJ,        # 'a'
    'ADV':  wn.ADV,        # 'r'
}

# Words that should never be substituted (function words, determiners, etc.)
_STOPWORDS = frozenset({
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'shall', 'can', 'must',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'its', 'our', 'their',
    'this', 'that', 'these', 'those',
    'who', 'whom', 'which', 'what', 'whose',
    'in', 'on', 'at', 'to', 'for', 'with', 'by', 'from', 'of', 'about',
    'not', 'no', 'nor', 'if', 'or', 'and', 'but', 'so', 'yet',
    'how', 'when', 'where', 'why',
})

# ---------------------------------------------------------------------------
# Register Heuristics
# ---------------------------------------------------------------------------

# Common informal / slang markers (simplified heuristic)
_INFORMAL_MARKERS = frozenset({
    'guy', 'guys', 'kid', 'kids', 'stuff', 'thing', 'things', 'cool',
    'okay', 'ok', 'yeah', 'yep', 'nope', 'gonna', 'wanna', 'gotta',
    'awesome', 'huge', 'big', 'lots', 'bunch', 'pretty', 'super',
})

# Latinate / technical suffixes that suggest formal register
_FORMAL_SUFFIXES = (
    'tion', 'sion', 'ment', 'ence', 'ance', 'ity', 'ous', 'ive',
    'ible', 'able', 'ical', 'ular', 'uous',
)


def _estimate_register(word: str) -> str:
    """Heuristic register estimation: formal / neutral / informal."""
    w = word.lower()
    if w in _INFORMAL_MARKERS:
        return 'informal'
    # Only apply suffix heuristic to words long enough to have a root + suffix
    if len(w) > 6 and any(w.endswith(s) for s in _FORMAL_SUFFIXES):
        return 'formal'
    if len(w) > 10:
        return 'formal'
    return 'neutral'


def _estimate_intensity(synset) -> float:
    """
    Rough intensity estimate based on synset depth in WordNet hierarchy.
    Deeper = more specific/intense. Normalised to [0, 1].
    """
    depth = synset.min_depth()
    return min(depth / 15.0, 1.0)


# ---------------------------------------------------------------------------
# Core: POS-aware Synonym Extraction
# ---------------------------------------------------------------------------

class LexicalPerturbationEngine:
    """
    Generates lexical perturbations via POS-aware WordNet synonym substitution
    with register/intensity control.

    Usage:
        engine = LexicalPerturbationEngine()
        results = engine.perturb("What is the capital of France?", n=5)
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        sbert_model: str = "all-MiniLM-L6-v2",
        nli_model: str = "cross-encoder/nli-deberta-v3-base",
        similarity_threshold: float = 0.85,
        device: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        """
        Args:
            spacy_model: spaCy model for POS tagging.
            sbert_model: Sentence-BERT model for semantic similarity.
            nli_model: Cross-encoder model for NLI entailment checking.
            similarity_threshold: Minimum SBERT cosine similarity to accept.
            device: 'cpu', 'cuda', or None (auto-detect).
            seed: Random seed for reproducibility. None for non-deterministic.
        """
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.similarity_threshold = similarity_threshold
        self.rng = random.Random(seed)

        # --- spaCy ---
        print("🔄 Loading spaCy model...")
        self.nlp = spacy.load(spacy_model)

        # --- Sentence-BERT ---
        print("🔄 Loading Sentence-BERT model...")
        from sentence_transformers import SentenceTransformer
        self.sbert = SentenceTransformer(sbert_model, device=self.device)

        # --- NLI Cross-Encoder ---
        print("🔄 Loading NLI cross-encoder...")
        from sentence_transformers import CrossEncoder
        self.nli = CrossEncoder(nli_model, device=self.device)

        # Label mapping — dynamically loaded from model config if available
        if hasattr(self.nli.model, 'config') and hasattr(self.nli.model.config, 'id2label'):
            self.nli_labels = [self.nli.model.config.id2label[i]
                               for i in range(len(self.nli.model.config.id2label))]
        else:
            self.nli_labels = ['contradiction', 'entailment', 'neutral']

        print(f"✅ Lexical Perturbation Engine ready (device: {self.device})")

    # -------------------------------------------------------------------
    # Synonym Extraction
    # -------------------------------------------------------------------

    def _get_candidates(
        self,
        word: str,
        wn_pos: str,
        register_filter: Optional[str] = None,
        max_intensity_shift: float = 0.5,
    ) -> List[SynonymCandidate]:
        """
        Get synonym candidates for a word, filtered by POS, register, and intensity.

        Args:
            word: The original word.
            wn_pos: WordNet POS tag (wn.NOUN, wn.VERB, etc).
            register_filter: If set, only return synonyms matching this register.
            max_intensity_shift: Maximum allowed intensity delta (absolute).

        Returns:
            List of SynonymCandidate objects, sorted by similarity descending.
        """
        candidates = []
        original_synsets = wn.synsets(word, pos=wn_pos)
        if not original_synsets:
            return []

        primary_synset = original_synsets[0]
        primary_intensity = _estimate_intensity(primary_synset)

        seen_synonyms: Set[str] = set()

        for synset in original_synsets:
            for lemma in synset.lemmas():
                synonym = lemma.name().replace("_", " ")

                # Skip multi-word synonyms to preserve token alignment & PCS accuracy
                if " " in synonym:
                    continue

                # Skip the original word and duplicates
                if synonym.lower() == word.lower() or synonym.lower() in seen_synonyms:
                    continue
                seen_synonyms.add(synonym.lower())

                # Wu-Palmer similarity between the primary synset and this synonym's synset
                sim = primary_synset.wup_similarity(synset)
                if sim is None:
                    sim = 0.0

                # Register estimation
                reg = _estimate_register(synonym)
                if register_filter and reg != register_filter:
                    continue

                # Intensity delta
                syn_intensity = _estimate_intensity(synset)
                intensity_delta = syn_intensity - primary_intensity
                if abs(intensity_delta) > max_intensity_shift:
                    continue

                candidates.append(SynonymCandidate(
                    original_word=word,
                    synonym=synonym,
                    pos=wn_pos,
                    synset_name=synset.name(),
                    similarity=sim,
                    register=reg,
                    intensity_delta=intensity_delta,
                ))

        # Sort by Wu-Palmer similarity descending (prefer closest meanings)
        candidates.sort(key=lambda c: c.similarity, reverse=True)
        return candidates

    # -------------------------------------------------------------------
    # Substitution Logic
    # -------------------------------------------------------------------

    def _find_substitutable_tokens(self, doc) -> List[Tuple[int, str, str]]:
        """
        Identify tokens in the spaCy Doc that are eligible for substitution.

        Returns:
            List of (token_index, word, wn_pos) tuples.
        """
        eligible = []
        for token in doc:
            # Skip punctuation, stopwords, named entities, numbers
            if (token.is_punct or token.is_space or token.is_digit
                    or token.like_num or token.ent_type_
                    or token.text.lower() in _STOPWORDS):
                continue

            wn_pos = _SPACY_TO_WN_POS.get(token.pos_)
            if wn_pos is None:
                continue

            # Only include if WordNet has synsets for this word+POS
            if wn.synsets(token.text, pos=wn_pos):
                eligible.append((token.i, token.text, wn_pos))

        return eligible

    def _apply_substitution(
        self,
        doc,
        substitutions: List[Tuple[int, str]],
    ) -> str:
        """
        Apply word substitutions to a spaCy Doc, preserving whitespace.

        Args:
            doc: spaCy Doc object.
            substitutions: List of (token_index, replacement_word) pairs.

        Returns:
            Reconstructed sentence string.
        """
        sub_map = dict(substitutions)
        tokens = []
        for token in doc:
            replacement = sub_map.get(token.i)
            if replacement is not None:
                # Preserve capitalisation pattern of the original
                if token.text[0].isupper() and replacement[0].islower():
                    replacement = replacement[0].upper() + replacement[1:]
                elif token.text.isupper():
                    replacement = replacement.upper()
                tokens.append(replacement)
            else:
                tokens.append(token.text)

            # Preserve trailing whitespace
            if token.whitespace_:
                tokens.append(token.whitespace_)

        return "".join(tokens)

    # -------------------------------------------------------------------
    # Semantic Validation Pipeline
    # -------------------------------------------------------------------

    def compute_similarity(self, original: str, perturbed: str) -> float:
        """Compute Sentence-BERT cosine similarity between two sentences."""
        embeddings = self.sbert.encode(
            [original, perturbed], convert_to_tensor=True
        )
        from sentence_transformers import util
        cos_sim = util.cos_sim(embeddings[0], embeddings[1]).item()
        return round(cos_sim, 4)

    def check_nli_entailment(self, original: str, perturbed: str) -> bool:
        """
        Bidirectional NLI entailment check using DeBERTa cross-encoder.
        Both directions must predict 'entailment' for the check to pass.
        """
        pairs = [(original, perturbed), (perturbed, original)]
        scores = self.nli.predict(pairs)

        for score_set in scores:
            predicted_label = self.nli_labels[score_set.argmax()]
            if predicted_label != 'entailment':
                return False
        return True

    def validate(self, original: str, perturbed: str) -> Tuple[bool, float, bool]:
        """
        Run the full semantic validation pipeline.

        Returns:
            (is_valid, similarity_score, nli_pass)
        """
        sim = self.compute_similarity(original, perturbed)
        if sim < self.similarity_threshold:
            return False, sim, False

        nli_pass = self.check_nli_entailment(original, perturbed)
        is_valid = nli_pass  # Must pass both gates
        return is_valid, sim, nli_pass

    # -------------------------------------------------------------------
    # Perturbation Complexity Score (PCS) — Lexical Axis
    # -------------------------------------------------------------------

    @staticmethod
    def compute_pcs_lexical(
        semantic_similarity: float,
        num_substitutions: int,
        total_content_words: int,
        avg_wup_similarity: float,
    ) -> float:
        """
        Compute the lexical component of the Perturbation Complexity Score.

        PCS_lexical = w1 * semantic_distance + w2 * substitution_ratio + w3 * synonym_distance

        Where:
            semantic_distance  = 1 - SBERT_cosine_similarity
            substitution_ratio = num_substitutions / total_content_words
            synonym_distance   = 1 - avg_wu_palmer_similarity

        Weights: w1=0.4, w2=0.3, w3=0.3 (tunable)
        Range: [0, 1]  (0 = trivial, 1 = maximal)
        """
        w1, w2, w3 = 0.4, 0.3, 0.3

        semantic_distance = 1.0 - semantic_similarity
        substitution_ratio = (num_substitutions / max(total_content_words, 1))
        synonym_distance = 1.0 - avg_wup_similarity

        pcs = w1 * semantic_distance + w2 * substitution_ratio + w3 * synonym_distance
        return round(min(max(pcs, 0.0), 1.0), 4)

    # -------------------------------------------------------------------
    # Main Perturbation Entry Point
    # -------------------------------------------------------------------

    def _weighted_choice(self, candidates: List[SynonymCandidate]) -> SynonymCandidate:
        """Select a synonym candidate weighted by Wu-Palmer similarity."""
        sims = [max(c.similarity, 0.01) for c in candidates]
        total = sum(sims)
        probs = [s / total for s in sims]
        r = self.rng.random()
        cumulative = 0.0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                return candidates[i]
        return candidates[-1]

    def perturb(
        self,
        sentence: str,
        n: int = 5,
        num_replacements_range: Tuple[int, int] = (1, 3),
        register_filter: Optional[str] = None,
        max_intensity_shift: float = 0.5,
        max_attempts: int = 150,
        run_validation: bool = True,
        only_validated: bool = True,
    ) -> List[PerturbationResult]:
        """
        Generate up to `n` validated lexical perturbations of the input sentence.

        Args:
            sentence: Original input sentence.
            n: Maximum number of perturbations to generate.
            num_replacements_range: (min, max) number of words to substitute per variant.
            register_filter: If set ('formal'/'neutral'/'informal'), only use synonyms
                             matching that register level.
            max_intensity_shift: Maximum allowed intensity change per synonym.
            max_attempts: Maximum generation attempts before giving up.
            run_validation: Whether to run the semantic validation pipeline.
            only_validated: If True, only count validated results toward n.

        Returns:
            List of PerturbationResult objects.
        """
        doc = self.nlp(sentence)
        eligible = self._find_substitutable_tokens(doc)

        if not eligible:
            warnings.warn(f"No substitutable tokens found in: '{sentence}'")
            return []

        # Pre-compute candidate synonyms for every eligible token
        candidate_map: Dict[int, List[SynonymCandidate]] = {}
        for idx, word, pos in eligible:
            cands = self._get_candidates(
                word, pos,
                register_filter=register_filter,
                max_intensity_shift=max_intensity_shift,
            )
            if cands:
                candidate_map[idx] = cands

        if not candidate_map:
            warnings.warn(f"No synonym candidates found for: '{sentence}'")
            return []

        total_content_words = len(eligible)
        substitutable_indices = list(candidate_map.keys())
        seen_texts: Set[str] = set()
        results: List[PerturbationResult] = []

        min_rep, max_rep = num_replacements_range
        max_rep = min(max_rep, len(substitutable_indices))
        min_rep = min(min_rep, max_rep)

        attempts = 0
        while len(results) < n and attempts < max_attempts:
            attempts += 1

            # Randomly choose how many words to replace
            k = self.rng.randint(min_rep, max_rep)
            chosen_indices = self.rng.sample(substitutable_indices, k)

            # Pick a synonym for each chosen position
            substitutions = []
            sub_details = []
            wup_sims = []

            for idx in chosen_indices:
                cand = self._weighted_choice(candidate_map[idx])
                substitutions.append((idx, cand.synonym))
                sub_details.append({
                    "original": cand.original_word,
                    "replacement": cand.synonym,
                    "pos": cand.pos,
                    "synset": cand.synset_name,
                    "wup_similarity": cand.similarity,
                    "register": cand.register,
                    "intensity_delta": cand.intensity_delta,
                })
                wup_sims.append(cand.similarity)

            # Reconstruct the perturbed sentence
            perturbed_text = self._apply_substitution(doc, substitutions)

            # Skip duplicates and identity
            if perturbed_text == sentence or perturbed_text in seen_texts:
                continue
            seen_texts.add(perturbed_text)

            # Validation
            avg_wup = sum(wup_sims) / len(wup_sims) if wup_sims else 0.0

            if run_validation:
                is_valid, sim_score, nli_pass = self.validate(sentence, perturbed_text)
            else:
                sim_score = self.compute_similarity(sentence, perturbed_text)
                nli_pass = False
                is_valid = sim_score >= self.similarity_threshold

            pcs = self.compute_pcs_lexical(
                semantic_similarity=sim_score,
                num_substitutions=len(substitutions),
                total_content_words=total_content_words,
                avg_wup_similarity=avg_wup,
            )

            result = PerturbationResult(
                text=perturbed_text,
                strategy="lexical",
                pcs_score=pcs,
                semantic_similarity=sim_score,
                nli_entailment=nli_pass,
                validated=is_valid,
                substitutions=sub_details,
            )
            # Only count validated results toward n when only_validated is True
            if not only_validated or is_valid:
                results.append(result)

        return results

    # -------------------------------------------------------------------
    # Structured JSON Output
    # -------------------------------------------------------------------

    def perturb_to_json(
        self,
        sentence: str,
        n: int = 5,
        **kwargs,
    ) -> Dict:
        """
        Generate perturbations and return structured JSON output
        matching the project's output specification.
        """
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
                    "substitutions": r.substitutions,
                }
                for r in results
            ],
        }


# ---------------------------------------------------------------------------
# Convenience: Quick Test
# ---------------------------------------------------------------------------

def quick_test():
    """Run a quick smoke test of the lexical perturbation engine."""
    import json

    engine = LexicalPerturbationEngine(seed=42)

    test_sentences = [
        "What is the capital of France?",
        "The scientist conducted a massive experiment in the laboratory.",
        "Natural selection is the primary mechanism of evolution.",
        "Which of the following best describes the function of mitochondria?",
    ]

    for sent in test_sentences:
        print(f"\n{'='*70}")
        output = engine.perturb_to_json(sent, n=5, run_validation=True)
        print(json.dumps(output, indent=2))
        valid = [p for p in output['perturbations'] if p['validated']]
        print(f"\n✅ {len(valid)}/{len(output['perturbations'])} passed validation")


if __name__ == "__main__":
    quick_test()
