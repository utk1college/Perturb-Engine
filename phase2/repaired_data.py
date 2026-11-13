"""Versioned, resumable repair. Never overwrite the failed v1 drafts."""
import copy
import random
import time
from collections import Counter
from pathlib import Path

from .common import ROOT, assert_disjoint, digest, file_hash, read, stamp, write
from .controlled import VERSION, candidates, source_issue, structural_guard


def fork_data(parent, work, config_path):
    parent, work = Path(parent).resolve(), Path(work).resolve()
    if parent == work or parent in work.parents or work in parent.parents:
        raise ValueError('New work directory must be separate from the parent')
    if not (parent / 'data/pools.json').is_file():
        raise ValueError('Completed parent source preparation is required')
    if any((parent / p).exists() and any((parent / p).iterdir()) for p in ('runs', 'evaluations')):
        raise ValueError('Repair protocol must be declared before any model runs/results')
    old = read(parent / 'lock.json')
    config = read(config_path)
    if config['protocol'] != 'phase2-redo-v2-syntax-repair':
        raise ValueError('Use phase2/config.repair.json')
    if config['models'] != old['config']['models'] or any(config[k] != old['config'][k] for k in ('sbert', 'nli')):
        raise ValueError('Repair must reuse the pinned models and validators')
    key = lambda s: tuple(s[k] for k in ('repo', 'config', 'split', 'role'))
    sources = {key(s): s for s in old['sources']}
    pinned_sources = []
    for spec in config['sources']:
        if key(spec) in sources:
            pinned_sources.append(sources[key(spec)])
        elif spec == {'repo': 'cais/mmlu', 'config': 'all', 'split': 'dev', 'role': 'dev'}:
            revisions = {s['revision'] for s in old['sources'] if s['repo'] == spec['repo'] and s['config'] == spec['config']}
            if len(revisions) != 1:
                raise ValueError('Cannot identify a unique pinned revision for the extra development split')
            pinned_sources.append({**spec, 'revision': revisions.pop()})
        else:
            raise ValueError('Repair must reuse pinned source revisions; only MMLU dev may be added to development')
    lineage = {'parent_lock_hash': file_hash(parent / 'lock.json'),
               'parent_pool_hash': file_hash(parent / 'data/pools.json'),
               'config_hash': digest(config)}
    if (work / 'lock.json').exists():
        current = read(work / 'lock.json')
        if current.get('lineage') != lineage or current['config_hash'] != digest(config):
            raise ValueError('Destination belongs to a different repair protocol')
        print('Existing repair lock verified; resume is safe.', flush=True)
        return
    if work.exists() and any(work.iterdir()):
        raise ValueError('Repair destination must be empty or have its matching lock')
    lock = {'config': config, 'config_hash': digest(config), 'created': stamp(),
            'models': old['models'], 'validators': old['validators'],
            'sources': pinned_sources, 'lineage': lineage}
    write(work / 'lock.json', lock)
    write(work / 'REPAIR_PROTOCOL.json', {'created': stamp(), 'lineage': lineage,
          'syntax_rules': VERSION, 'subject_scope': 'all 57 MMLU subjects; auxiliary training labels may be unknown',
          'selection': 'Fixed source order and syntax eligibility only; no model accuracy/predictions used.',
          'cohort': 'Only records with a retained syntactic pair enter any clean/perturbed comparison.',
          'validation': config['syntactic_validation'],
          'development_sources': 'MMLU validation plus official dev (few-shot) examples. Both excluded from training/test.',
          'limitation': 'Controlled syntax subset, not a full-MMLU score or broad arbitrary-syntax robustness claim.',
          'recovery': 'Original workspace unchanged. Cached HF downloads reused; expanded pools rescanned.'})
    print(f'Repair protocol created in {work}. Parent data remains untouched.', flush=True)


class Backend:
    def __init__(self, lock, device):
        from huggingface_hub import snapshot_download
        from src.syntactic_perturbation import SyntacticPerturbationEngine
        from src.lexical_perturbation import LexicalPerturbationEngine
        from src.pragmatic_perturbation import PragmaticPerturbationEngine
        paths = {k: snapshot_download(v['repo'], revision=v['revision']) for k, v in lock['validators'].items()}
        self.validator = SyntacticPerturbationEngine(sbert_model=paths['sbert'], nli_model=paths['nli'], device=device)
        self.nlp = self.validator.nlp
        self.engines = {}
        for axis, cls, threshold in [('lexical', LexicalPerturbationEngine, .85), ('pragmatic', PragmaticPerturbationEngine, .75)]:
            engine = cls.__new__(cls)
            for field in ('device', 'nlp', 'sbert', 'nli', 'nli_labels'):
                setattr(engine, field, getattr(self.validator, field))
            engine.similarity_threshold, engine.rng = threshold, random.Random(42)
            self.engines[axis] = engine
        labels = self.validator.nli_labels
        if not any(str(label).lower() == 'entailment' for label in labels):
            raise ValueError(f'NLI label mapping has no entailment label: {labels}')

    def validate_many(self, pairs):
        # Batched GPU inference instead of one GPU call per candidate.
        if not pairs:
            return []
        texts = [text for pair in pairs for text in pair]
        emb = self.validator.sbert.encode(texts, normalize_embeddings=True, batch_size=64,
                                         convert_to_numpy=True, show_progress_bar=False)
        similarities = (emb[::2] * emb[1::2]).sum(axis=1).tolist()
        both = [pair for a, b in pairs for pair in ((a, b), (b, a))]
        scores = self.validator.nli.predict(both, batch_size=16, show_progress_bar=False)
        labels = self.validator.nli_labels
        entailments = [str(labels[int(score.argmax())]).lower() == 'entailment' for score in scores]
        return [(float(sim), bool(entailments[2*i] and entailments[2*i+1])) for i, sim in enumerate(similarities)]

    def other_axes(self, r, seed):
        from .data import safe_change
        out = {}
        for axis, engine in self.engines.items():
            engine.rng = random.Random(digest([seed, r['id'], axis]))
            results = engine.perturb(r['question'], n=8, run_validation=True, only_validated=True)
            accepted = [v for v in results if safe_change(r['question'], v.text)]
            if accepted:
                v = accepted[0]
                details = v.substitutions if axis == 'lexical' else v.transformations
                family = details[0].get('type', axis) if details and isinstance(details[0], dict) else axis
                out[axis] = {'text': v.text, 'family': family, 'validated': v.validated,
                             'similarity': v.semantic_similarity, 'pcs': v.pcs_score, 'nli': v.nli_entailment}
        return out


def build_repaired(work, device='cuda', backend=None):
    from .data import export_review
    work = Path(work)
    if (work / 'data/seal.json').exists():
        raise ValueError('Already frozen')
    lock = read(work / 'lock.json')
    config = lock['config']
    pools = read(work / 'data/pools.json')
    assert_disjoint(pools)
    paths = ['phase2/controlled.py', 'phase2/repaired_data.py', 'src/lexical_perturbation.py', 'src/pragmatic_perturbation.py']
    identity = digest({'lock': file_hash(work / 'lock.json'), 'pools': file_hash(work / 'data/pools.json'),
                       'rules': {p: file_hash(ROOT / p) for p in paths}})
    # Verify resume identity BEFORE loading models or modifying drafts.
    for split in pools:
        path = work / 'data' / f'{split}.draft.json'
        if path.exists() and read(path).get('build_identity') != identity:
            raise ValueError('Draft was generated with different code/data; use a new work directory')
    backend = backend or Backend(lock, device)
    for split in ('train', 'dev', 'test'):
        path = work / 'data' / f'{split}.draft.json'
        draft = read(path) if path.exists() else {'records': [], 'processed': 0, 'rejections': [], 'build_identity': identity}
        target = config['sizes'][split]
        families = Counter(r['variants']['syntactic']['family'] for r in draft['records'])
        start = time.perf_counter()
        start_cursor = draft['processed']
        print(f'Build {split}: resume {start_cursor:,}/{len(pools[split]):,}; pairs {len(draft["records"]):,}/{target:,}', flush=True)
        while draft['processed'] < len(pools[split]) and len(draft['records']) < target:
            begin = draft['processed']
            batch = pools[split][begin:begin + config.get('validation_batch', 32)]
            pending, reasons = [], {}
            for r in batch:
                issue = source_issue(r, config.get('max_question_chars', 1800))
                if issue:
                    reasons[r['id']] = issue
                    continue
                generated = candidates(backend.nlp(r['question']))
                generated = [(text, family) for text, family in generated if structural_guard(r['question'], text)]
                if not generated:
                    reasons[r['id']] = 'no_applicable_controlled_syntax_rule'
                pending.extend((r, text, family) for text, family in generated)
            checks = backend.validate_many([(r['question'], text) for r, text, _ in pending]) if pending else []
            if len(checks) != len(pending):
                raise ValueError('Validator result count mismatch')
            accepted = {}
            for (r, text, family), (sim, nli) in zip(pending, checks):
                if sim >= .85:
                    accepted.setdefault(r['id'], []).append({'text': text, 'family': family, 'validated': True,
                        'similarity': sim, 'nli': nli, 'pcs': None, 'generator': VERSION,
                        'validation': config['syntactic_validation']})
            for r in batch:
                if len(draft['records']) >= target:
                    break
                if r['id'] in accepted:
                    copy_r = copy.deepcopy(r)
                    variant = min(accepted[r['id']], key=lambda v: (families[v['family']], -v['similarity']))
                    copy_r['variants'] = {'syntactic': variant}
                    if split != 'train':
                        copy_r['variants'].update(backend.other_axes(copy_r, config['seed']))
                    draft['records'].append(copy_r)
                    families[variant['family']] += 1
                else:
                    draft['rejections'].append({'id': r['id'], 'reason': reasons.get(r['id'], 'similarity_below_0.85')})
                draft['processed'] += 1
            write(path, draft)
            elapsed = time.perf_counter() - start
            status = {'stage': 'build', 'split': split, 'processed': draft['processed'], 'pool_size': len(pools[split]),
                      'pairs': len(draft['records']), 'target': target, 'families': dict(families),
                      'elapsed_seconds': round(elapsed), 'updated': stamp()}
            write(work / 'data/build_status.json', status)
            rate = (draft['processed'] - start_cursor) / max(elapsed, .001)
            print(f'Build {split}: scanned {draft["processed"]:,}/{len(pools[split]):,}; pairs {len(draft["records"]):,}/{target:,}; {rate:.1f} source rows/s', flush=True)
    drafts = {s: read(work / 'data' / f'{s}.draft.json') for s in pools}
    assert_disjoint({s: d['records'] for s, d in drafts.items()})
    write(work / 'data/build_audit.json', {'generator': VERSION, 'validation': config['syntactic_validation'],
          'counts': {s: len(d['records']) for s, d in drafts.items()},
          'families': {s: dict(Counter(r['variants']['syntactic']['family'] for r in d['records'])) for s, d in drafts.items()},
          'rejections': {s: dict(Counter(r['reason'] for r in d['rejections'])) for s, d in drafts.items()},
          'subjects': {s: dict(Counter(r['subject'] for r in d['records'])) for s, d in drafts.items()},
          'selection': 'Syntax eligibility and fixed source order; no model predictions used.',
          'pcs': 'Not computed for controlled syntax; null is not zero.'})
    export_review(work)
    missing = [f'{s}: {len(d["records"])} < {config["minimum_sizes"][s]}' for s, d in drafts.items()
               if len(d['records']) < config['minimum_sizes'][s]]
    if missing:
        raise ValueError('Insufficient controlled syntax coverage: ' + '; '.join(missing) + '. Draft/audit saved; no training permitted.')
