"""Source provenance, deduplication, perturbations, human review, and freeze."""
import csv
import random
import re
import sqlite3
import time
import warnings
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from .common import ROOT, LETTERS, assert_disjoint, digest, file_hash, normalize, read, record_id, stamp, write


class DuplicateIndex:
    """Exact stems/token bags plus bounded rare-content-token fuzzy retrieval.

    Fuzzy retrieval is a screening heuristic, not an exhaustive semantic search.
    Common postings used to dominate runtime; never enumerate those postings.
    """
    VERSION = 'content-token-v2'
    STOP_WORDS = frozenset('a an the and or of to in on at for from with by is are was were be been being what which who whom how why when where following statement statements question questions answer answers correct incorrect true false most one all these this that those it its as about would could should can does do did have has had if then than'.split())
    POSTING_LIMIT = 256
    CANDIDATE_LIMIT = 512

    def __init__(self):
        self.texts = {}
        self.tokens = defaultdict(set)
        self.token_sets = {}
        self.bags = {}
        self.stats = Counter()

    def find(self, text):
        text = normalize(text)
        if text in self.texts:
            self.stats['exact_matches'] += 1
            return self.texts[text]
        words = re.findall(r'\w+', text)
        bag = tuple(sorted(words))
        if bag in self.bags:
            self.stats['token_bag_matches'] += 1
            return self.bags[bag]
        tokens = frozenset(words)
        content = tokens - self.STOP_WORDS
        rare = sorted((t for t in content if 0 < len(self.tokens.get(t, ())) <= self.POSTING_LIMIT),
                      key=lambda token: (len(self.tokens[token]), token))[:4]
        # At most four small postings; cap verification after shared-token ranking.
        hits = Counter(other for token in rare for other in self.tokens[token])
        candidates = [other for other, _ in sorted(hits.items(), key=lambda pair: (-pair[1], pair[0]))[:self.CANDIDATE_LIMIT]]
        self.stats['queries'] += 1
        self.stats['bounded_queries'] += int(len(hits) > self.CANDIDATE_LIMIT)
        for other in sorted(candidates):
            other_tokens = self.token_sets[other]
            self.stats['candidate_checks'] += 1
            overlap = len(tokens & other_tokens) / max(1, len(tokens | other_tokens))
            if overlap >= 0.7 or (overlap >= 0.4 and SequenceMatcher(None, text, other).ratio() >= 0.9):
                self.stats['fuzzy_matches'] += 1
                return self.texts[other]
        return None

    def add(self, text, identity):
        text = normalize(text)
        self.texts[text] = identity
        words = re.findall(r'\w+', text)
        tokens = frozenset(words)
        self.token_sets[text] = tokens
        self.bags[tuple(sorted(words))] = identity
        for token in tokens - self.STOP_WORDS:
            self.tokens[token].add(text)


def scan_sources(work, lock, loader):
    """Commit scan cursor/accepted rows atomically every 500 rows or 5 seconds."""
    work = Path(work)
    config = lock['config']
    data = work / 'data'
    data.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(data / 'prepare.sqlite3')
    database.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    database.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, role TEXT NOT NULL, payload TEXT NOT NULL)')
    database.execute('CREATE TABLE IF NOT EXISTS exclusions (payload TEXT NOT NULL)')
    import json
    identity = digest({'lock': lock, 'policy': DuplicateIndex.VERSION})
    saved = database.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
    if saved and saved[0] != identity:
        database.close()
        raise ValueError('Source scan checkpoint differs from this configuration/policy')
    database.execute('INSERT OR IGNORE INTO meta VALUES (?, ?)', ('identity', identity))
    database.commit()
    index = DuplicateIndex()
    for path in [ROOT / 'benchmark/data/test_suite_v2.json', ROOT / 'benchmark/data/phase2_test_suite.json']:
        for row in read(path)['test_suite']:
            question = row.get('original_question', row.get('question'))
            index.add(question, 'historical:' + record_id(question))
    restored = 0
    for (payload,) in database.execute('SELECT payload FROM records ORDER BY rowid'):
        r = json.loads(payload)
        index.add(r['question'], r['id'])
        restored += 1
    saved_stats = database.execute("SELECT value FROM meta WHERE key='stats'").fetchone()
    if saved_stats:
        index.stats.update(json.loads(saved_stats[0]))
    print(f'Prepare: restored {restored:,} accepted questions; cached downloads are reused.', flush=True)
    sources = [s for role in ('test', 'dev', 'train') for s in lock['sources'] if s['role'] == role]
    try:
        for source_number, source in enumerate(sources):
            role = source['role']
            cursor_key = f'cursor:{source_number}'
            row = database.execute('SELECT value FROM meta WHERE key=?', (cursor_key,)).fetchone()
            cursor = int(row[0]) if row else 0
            print(f'Prepare: loading cached {source["repo"]}/{source["config"]}/{source["split"]}', flush=True)
            ds = loader(source['repo'], source['config'], split=source['split'], revision=source['revision'])
            # Shuffle indices, avoiding a copy of every potentially long question.
            positions = list(range(len(ds)))
            random.Random(config['seed']).shuffle(positions)
            start, last_save = time.perf_counter(), time.perf_counter()
            start_cursor = cursor
            print(f'Prepare {role}: starting {cursor:,}/{len(ds):,}', flush=True)
            for position in range(cursor, len(ds)):
                i = positions[position]
                r = source_row(ds[i], source, i)
                if r is not None and (role == 'train' or config.get('subject_scope') == 'all' or r['subject'] in config['subjects']):
                    duplicate = index.find(r['question'])
                    if duplicate:
                        exclusion = {'id': r['id'], 'role': role, 'reason': 'exact_or_near_duplicate', 'matches': duplicate}
                        database.execute('INSERT INTO exclusions VALUES (?)', (json.dumps(exclusion),))
                    else:
                        index.add(r['question'], r['id'])
                        database.execute('INSERT INTO records VALUES (?, ?, ?)', (r['id'], role, json.dumps(r, ensure_ascii=False)))
                cursor = position + 1
                now = time.perf_counter()
                if cursor % 500 == 0 or now - last_save >= 5 or cursor == len(ds):
                    database.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', (cursor_key, str(cursor)))
                    database.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', ('stats', json.dumps(dict(index.stats))))
                    database.commit()
                    rate = (cursor - start_cursor) / max(now - start, 0.001)
                    eta = (len(ds) - cursor) / max(rate, 0.001)
                    accepted = database.execute('SELECT COUNT(*) FROM records WHERE role=?', (role,)).fetchone()[0]
                    status = {'stage': 'prepare', 'source': source, 'processed': cursor, 'total': len(ds),
                              'accepted': accepted, 'rows_per_second': round(rate, 1),
                              'source_eta_seconds': round(eta), 'updated': stamp()}
                    write(data / 'prepare_status.json', status)
                    print(f'Prepare {role}: {cursor:,}/{len(ds):,}; accepted {accepted:,}; {rate:.0f} rows/s; source ETA {eta/60:.1f} min', flush=True)
                    last_save = time.perf_counter()
            # Also record empty-source completion.
            database.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', (cursor_key, str(cursor)))
            database.commit()
        pools = {'train': [], 'dev': [], 'test': []}
        for role, payload in database.execute('SELECT role, payload FROM records ORDER BY rowid'):
            pools[role].append(json.loads(payload))
        exclusions = [json.loads(row[0]) for row in database.execute('SELECT payload FROM exclusions')]
        return pools, exclusions, dict(index.stats)
    finally:
        database.close()  # Roll back uncommitted rows with their uncommitted cursor.


def source_row(row, spec, index):
    # MMLU auxiliary configurations can contain nested records.
    if 'question' not in row and isinstance(row.get('train'), dict):
        row = row['train']
    choices = row.get('choices')
    answer = row.get('answer')
    if isinstance(choices, dict):  # Optional ai2_arc sources.
        labels = choices['label']
        answer = labels.index(row['answerKey'])
        choices = choices['text']
    if not isinstance(choices, list) or len(choices) != 4:
        return None
    if isinstance(answer, str):
        answer = LETTERS.index(answer) if answer in LETTERS and len(answer) == 1 else int(answer)
    question = row['question'].strip()
    return {'id': record_id(question), 'question': question, 'choices': choices,
            'answer': LETTERS[int(answer)], 'subject': row.get('subject') or ('unknown_auxiliary' if spec['role'] == 'train' else spec['config']),
            'source': {**spec, 'row': index}, 'variants': {}}


def safe_change(original, changed):
    # Conservative screening. Human label checks are still required.
    if normalize(original) == normalize(changed) or not changed.strip():
        return False
    if re.findall(r'[-+]?\d+(?:\.\d+)?', original) != re.findall(r'[-+]?\d+(?:\.\d+)?', changed):
        return False
    neg = r'\b(?:not|never|no|without|except|least)\b'
    if Counter(re.findall(neg, original.casefold())) != Counter(re.findall(neg, changed.casefold())):
        return False
    return 0.65 <= len(changed) / max(1, len(original)) <= 1.65


def prepare(work, config_path):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    work = Path(work)
    if (work / 'data' / 'seal.json').exists():
        raise ValueError('Dataset is frozen; choose a new work directory for a new protocol')
    config = read(config_path)
    if (work / 'lock.json').exists():
        lock = read(work / 'lock.json')
        if lock['config_hash'] != digest(config):
            raise ValueError('Configuration differs from existing source lock')
    else:
        api = HfApi()
        lock = {'config': config, 'config_hash': digest(config), 'created': stamp(),
                'models': {k: {'repo': v, 'revision': api.model_info(v).sha} for k, v in config['models'].items()},
                'validators': {k: {'repo': config[k], 'revision': api.model_info(config[k]).sha} for k in ('sbert', 'nli')},
                'sources': [{**s, 'revision': api.dataset_info(s['repo']).sha} for s in config['sources']]}
        write(work / 'lock.json', lock)
    if (work / 'data' / 'pools.json').exists():
        print('Source pools already prepared; reuse pinned pools.')
        return
    pools, exclusions, stats = scan_sources(work, lock, load_dataset)
    # Subject round-robin is explicit; shortages are recorded rather than hidden.
    for role, rows in pools.items():
        groups = defaultdict(list)
        for r in rows:
            groups[r['subject']].append(r)
        ordered = []
        while groups:
            for subject in sorted(list(groups)):
                ordered.append(groups[subject].pop())
                if not groups[subject]:
                    del groups[subject]
        limit = config.get('pool_sizes', {}).get(role, config['max_candidates'] if role == 'train' else config['sizes'][role])
        pools[role] = ordered[:limit]
    assert_disjoint(pools)
    write(work / 'data/source_audit.json', {'exclusions': exclusions, 'counts': {s: len(v) for s, v in pools.items()},
          'subjects': {s: dict(Counter(r['subject'] for r in v)) for s, v in pools.items()},
          'duplicate_policy': {'version': DuplicateIndex.VERSION, 'posting_limit': DuplicateIndex.POSTING_LIMIT,
          'candidate_limit': DuplicateIndex.CANDIDATE_LIMIT, 'statistics': stats,
          'limitation': 'Bounded lexical retrieval is not exhaustive paraphrase detection.'}})
    write(work / 'data/pools.json', pools)
    print('Prepare complete: pools.json and source_audit.json saved. Starting perturbations next.', flush=True)


def build(work, device='cuda'):
    if read(Path(work) / 'lock.json')['config']['protocol'] == 'phase2-redo-v2-syntax-repair':
        from .repaired_data import build_repaired
        return build_repaired(work, device)
    from huggingface_hub import snapshot_download
    from src.lexical_perturbation import LexicalPerturbationEngine
    from src.syntactic_perturbation import SyntacticPerturbationEngine, SyntacticTransformation
    from src.pragmatic_perturbation import PragmaticPerturbationEngine
    work = Path(work)
    if (work / 'data/seal.json').exists():
        raise ValueError('Already frozen')
    lock = read(work / 'lock.json')
    config = lock['config']
    models = {k: snapshot_download(v['repo'], revision=v['revision']) for k, v in lock['validators'].items()}
    syn = SyntacticPerturbationEngine(sbert_model=models['sbert'], nli_model=models['nli'], device=device)
    # Reuse pinned validators, avoiding three redundant SBERT/NLI GPU copies.
    lex = LexicalPerturbationEngine.__new__(LexicalPerturbationEngine)
    prag = PragmaticPerturbationEngine.__new__(PragmaticPerturbationEngine)
    for engine, threshold in ((lex, 0.85), (prag, 0.75)):
        engine.device, engine.nlp = syn.device, syn.nlp
        engine.sbert, engine.nli = syn.sbert, syn.nli
        engine.nli_labels = syn.nli_labels
        engine.similarity_threshold = threshold
        engine.rng = random.Random(config['seed'])
    from .transforms import adjunct_candidates
    original = syn._generate_candidates
    def candidates(text):
        return original(text) + [(t, SyntacticTransformation(transform_type=f, description='Conservative adjunct movement',
                                original_structure='original adjunct position', new_structure='moved adjunct'))
                                for t, f in adjunct_candidates(syn.nlp(text))]
    syn._generate_candidates = candidates
    engines = {'syntactic': syn, 'lexical': lex, 'pragmatic': prag}
    pools = read(work / 'data/pools.json')
    warnings.filterwarnings('ignore', message='No .*')
    for split in ('train', 'dev', 'test'):
        journal = work / 'data' / f'{split}.draft.json'
        draft = read(journal) if journal.exists() else {'records': [], 'processed': 0, 'rejections': []}
        families = Counter(r['variants']['syntactic']['family'] for r in draft['records'] if 'syntactic' in r['variants'])
        while draft['processed'] < len(pools[split]) and (split != 'train' or len(draft['records']) < config['sizes']['train']):
            r = pools[split][draft['processed']]
            axes = ('syntactic',) if split == 'train' else ('syntactic', 'lexical', 'pragmatic')
            for axis in axes:
                # Restarting a draft produces the same stochastic candidates.
                engines[axis].rng = random.Random(digest([config['seed'], r['id'], axis]))
                results = engines[axis].perturb(r['question'], n=8, run_validation=True, only_validated=True)
                accepted = [v for v in results if safe_change(r['question'], v.text)]
                if accepted:
                    def family(v):
                        details = v.substitutions if axis == 'lexical' else v.transformations
                        return details[0].get('type', axis) if details and isinstance(details[0], dict) else axis
                    v = min(accepted, key=lambda v: (families[family(v)], -v.semantic_similarity)) if axis == 'syntactic' else accepted[0]
                    r['variants'][axis] = {'text': v.text, 'family': family(v), 'validated': v.validated,
                                           'similarity': v.semantic_similarity, 'pcs': v.pcs_score, 'nli': v.nli_entailment}
                    if axis == 'syntactic':
                        families[family(v)] += 1
            if split != 'train' or 'syntactic' in r['variants']:
                draft['records'].append(r)
            else:
                draft['rejections'].append({'id': r['id'], 'reason': 'no_safe_validated_syntactic_variant'})
            draft['processed'] += 1
            write(journal, draft)
            if draft['processed'] % 10 == 0:
                print(split, 'processed', draft['processed'], 'accepted', len(draft['records']), flush=True)
    export_review(work)


def review_key(r, axis):
    return digest({'id': r['id'], 'axis': axis, 'variant': r['variants'][axis]})


def export_review(work):
    work = Path(work)
    path = work / 'data/review.csv'
    existing = {}
    if path.exists():
        with path.open(encoding='utf-8', newline='') as f:
            existing = {r['key']: r for r in csv.DictReader(f)}
    rows = []
    for split in ('train', 'dev', 'test'):
        records = read(work / 'data' / f'{split}.draft.json')['records']
        ordered = sorted(records, key=lambda r: digest([r['id'], split]))
        sample = {r['id'] for r in ordered[:200 if split == 'train' else 100]}
        for r in records:
            for axis, v in r['variants'].items():
                required = (split == 'test' and axis == 'syntactic') or r['id'] in sample
                key = review_key(r, axis)
                rows.append({'key': key, 'split': split, 'id': r['id'], 'axis': axis, 'family': v['family'],
                             'required': str(int(required)), 'original': r['question'], 'variant': v['text'],
                             'choices': ' | '.join(r['choices']), 'answer': r['answer'],
                             'decision': existing.get(key, {}).get('decision', ''),
                             'reviewer': existing.get(key, {}).get('reviewer', ''),
                             'notes': existing.get(key, {}).get('notes', '')})
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['key'])
        writer.writeheader()
        writer.writerows(rows)
    print('Review', path, ': required rows need accept/reject, reviewer name, and notes for rejection.')


def freeze(work):
    work = Path(work)
    if (work / 'data/seal.json').exists():
        from .common import frozen_data
        frozen_data(work)
        print('Existing seal verified.')
        return
    with (work / 'data/review.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len({r['key'] for r in rows}) != len(rows):
        raise ValueError('Duplicate review keys')
    reviews = {r['key']: r for r in rows}
    config = read(work / 'lock.json')['config']
    paired_only = config.get('protocol') == 'phase2-redo-v2-syntax-repair'
    splits = {}
    expected_keys = set()
    for split in ('train', 'dev', 'test'):
        result = []
        records = read(work / 'data' / f'{split}.draft.json')['records']
        sample = {r['id'] for r in sorted(records, key=lambda r: digest([r['id'], split]))[:200 if split == 'train' else 100]}
        for r in records:
            for axis in list(r['variants']):
                key = review_key(r, axis)
                expected_keys.add(key)
                review = reviews.get(key)
                required = (split == 'test' and axis == 'syntactic') or r['id'] in sample
                if review is None or (required and (review['decision'] not in ('accept', 'reject') or not review['reviewer'].strip())):
                    raise ValueError(f'Missing review: {split}/{r["id"]}/{axis}')
                if review['decision'] == 'reject':
                    if not review['notes'].strip():
                        raise ValueError('Rejected review needs a reason')
                    del r['variants'][axis]
            if (split != 'train' and not paired_only) or 'syntactic' in r['variants']:
                result.append(r)
        splits[split] = result
    if expected_keys != set(reviews):
        raise ValueError('Review file does not match the current drafts')
    assert_disjoint(splits)
    for split, rs in splits.items():
        if len(rs) < config['minimum_sizes'][split]:
            raise ValueError(f'{split} too small: {len(rs)}. Revise data protocol in a new workspace.')
        if split != 'train' and sum('syntactic' in r['variants'] for r in rs) < config['minimum_sizes'][split]:
            raise ValueError(f'{split} has insufficient reviewed syntactic coverage')
    # Check EVERY split before writing any frozen output or seal.
    for split, rs in splits.items():
        write(work / 'data' / f'{split}.json', rs)
    write(work / 'data/seal.json', {'created': stamp(), 'data_hash': digest(splits),
          'lock_hash': file_hash(work / 'lock.json'), 'review_hash': file_hash(work / 'data/review.csv'),
          'counts': {s: len(v) for s, v in splits.items()},
          'coverage': {s: dict(Counter(a for r in rs for a in r['variants'])) for s, rs in splits.items()}})
