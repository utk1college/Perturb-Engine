"""Expand evaluation from existing audited rule attempts; keep training fixed."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .common import digest, file_hash, normalized, read_json, write_json, write_rows
from .engine import Engine, SHALLOW_RULES
from .lab_inference import dataset_rows


def expand(base, bank, output, minimum_validation=1000):
    base, bank, output = map(Path, (base, bank, output))
    if output.exists():
        raise FileExistsError(output)
    rows, _ = dataset_rows(base)
    lock = read_json(bank / 'manifest.json')
    if file_hash(bank / 'groups.jsonl') != lock['files']['groups.jsonl']:
        raise ValueError('Candidate bank hash mismatch')
    ids, originals, texts, bags, passages = set(), set(), set(), set(), {}

    def remember(r):
        ids.add(r['id'])
        originals.add(normalized(r['question']))
        context = normalized(r.get('context', ''))
        for text in [r['question'], *r['variants'].values()]:
            texts.add((context, normalized(text)))
        bags.add((context, tuple(sorted(normalized(r['question']).split()))))
        if context:
            passages[context] = r['role']

    for values in rows.values():
        for r in values:
            remember(r)
    counts, review, additions = Counter(), [], []
    engine = Engine()
    # Source bank order is fixed and hash-locked; no model scores are consulted.
    with (bank / 'groups.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            role = {'transfer': 'test', 'rule_development': 'train'}.get(r['role'], r['role'])
            if role not in {'validation', 'test'} or r['id'] in ids:
                continue
            chosen = {}
            for family in ('lexical', 'syntactic'):
                options = [v for v in r['variants'] if v['family'] == family]
                if options:
                    chosen[family] = min(options, key=lambda v: (v['rule'] in SHALLOW_RULES, digest(v['id'])))
            if len(chosen) != 2:
                counts['missing_family'] += 1
                continue
            if chosen['syntactic']['rule'] == 'syntactic.choice_fronting':
                regenerated, _ = engine.generate(r['question'], r['choices'])
                matches = [v for v in regenerated if v['rule'] == 'syntactic.choice_fronting']
                if not matches:
                    counts['choice_fronting_grammar_rejected'] += 1
                    continue
                chosen['syntactic'] = matches[0]
            context, original = normalized(r.get('context', '')), normalized(r['question'])
            versions = [r['question'], *[v['text'] for v in chosen.values()]]
            bag = (context, tuple(sorted(original.split())))
            if (original in originals or bag in bags or len(set(map(normalized, versions))) != 3
                    or any((context, normalized(t)) in texts for t in versions)
                    or (context in passages and passages[context] != role)):
                counts['duplicate_or_split_overlap'] += 1
                continue
            record = {**r, 'role': role, 'variants': {f: v['text'] for f, v in chosen.items()},
                      'selected_candidates': {f: v['id'] for f, v in chosen.items()},
                      'selected_rules': {f: v['rule'] for f, v in chosen.items()},
                      'simple_rules': [v['rule'] for v in chosen.values() if v['rule'] in SHALLOW_RULES],
                      'status': 'candidate'}
            rows[role].append(record)
            additions.append({'id': r['id'], 'split': role, 'source': r['source'],
                              'selected_rules': record['selected_rules'], 'simple_rules': record['simple_rules']})
            remember(record)
            for family, v in chosen.items():
                review.append({'id': r['id'], 'split': role, 'family': family, 'rule': v['rule'],
                    'original': r['question'], 'variant': v['text'], 'context': r.get('context', ''),
                    'choices': ' | '.join(r['choices']), 'answer': r['answer'],
                    'same_meaning': '', 'same_answer': '', 'grammatical': '', 'reviewer': ''})
    # User-requested reporting size, fixed before model inference; not a score cutoff.
    new_test = {r['id'] for r in additions if r['split'] == 'test'}
    blocks = defaultdict(list)
    for r in rows['test']:
        key = ('passage', normalized(r['context'])) if r.get('context') else ('id', r['id'])
        blocks[key].append(r)
    moved = set()
    for key in sorted(blocks, key=lambda k: digest(['validation-allocation-20261029', k])):
        if len(rows['validation']) >= minimum_validation:
            break
        block = blocks[key]
        if not all(r['id'] in new_test for r in block):
            continue
        if len(rows['test']) - len(moved) - len(block) < 1000:
            continue
        for r in block:
            r['role'] = 'validation'
            rows['validation'].append(r)
            moved.add(r['id'])
    rows['test'] = [r for r in rows['test'] if r['id'] not in moved]
    if any(len(v) < 1000 for v in rows.values()):
        raise ValueError('Not enough unique complete groups for three four-digit splits')
    for r in additions:
        if r['id'] in moved:
            r['split'] = 'validation'
    for r in review:
        if r['id'] in moved:
            r['split'] = 'validation'
    output.mkdir(parents=True)
    # Byte-identical training, including its order and all metadata.
    (output / 'train.jsonl').write_bytes((base / 'train.jsonl').read_bytes())
    for split in ('validation', 'test'):
        write_rows(output / (split + '.jsonl'), rows[split])
    manifest = {'status': 'automatically screened candidates; independent review pending',
        'split_originals': {s: len(v) for s, v in rows.items()},
        'files': {s + '.jsonl': file_hash(output / (s + '.jsonl')) for s in rows},
        'base_manifest_sha256': file_hash(base / 'manifest.json'),
        'bank_groups_sha256': file_hash(bank / 'groups.jsonl'),
        'training_unchanged': True, 'previous_evaluation_records_preserved': True,
        'validation_allocation': {'minimum_originals': minimum_validation, 'new_test_questions_assigned_to_validation': len(moved),
            'method': 'fixed hash order; entire passages together; existing evaluation assignments preserved'},
        'selection': 'all complete held-out groups; primary rules preferred; simple existing rules allowed; no prediction-based selection',
        'duplicate_checks': 'normalized originals, all versions, shared passages across splits, exact token multisets',
        'limitations': 'No complete semantic deduplication or independent rewrite-equivalence review. Expanded test is exploratory after earlier test inspection.',
        'added': dict(Counter(r['split'] for r in additions)), 'excluded': dict(counts),
        'simple_rules_in_additions': dict(Counter(rule for r in additions for rule in r['simple_rules'])),
        'sources_by_split': {s: dict(Counter(r['source']['repo'] for r in v)) for s, v in rows.items()}}
    write_json(output / 'manifest.json', manifest)
    write_json(output / 'additions.json', additions)
    with (output / 'review_additions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        if review:
            writer = csv.DictWriter(stream, fieldnames=list(review[0]))
            writer.writeheader()
            writer.writerows(review)
    dataset_rows(output)
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True)
    p.add_argument('--bank', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    expand(a.base, a.bank, a.output)
