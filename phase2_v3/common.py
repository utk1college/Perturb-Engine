"""Integrity boundaries shared by every v3 stage."""
from pathlib import Path

from phase2.common import ROOT, digest, read, write, file_hash, stamp, validate_record

PARTITIONS = ('qualification', 'train', 'dev', 'test', 'transfer')
ARMS = ('clean', 'augmented', 'consistency')
SYNTAX_AXES = ('perturbation_1', 'perturbation_2')


def evaluation_axes(record):
    return ('original',) + SYNTAX_AXES


def code_hash():
    files = list((ROOT / 'phase2').glob('*.py')) + list((ROOT / 'phase2_v3').glob('*.py'))
    files += [ROOT / 'phase2/requirements.txt', ROOT / 'phase2_v3/config.json']
    return digest({p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(files)})


def check_groups(splits):
    seen, texts = {}, {}
    from phase2.common import normalize
    for split, rows in splits.items():
        for r in rows:
            validate_record(r)
            if r['id'] in seen:
                raise ValueError(f'Duplicate question group: {seen[r["id"]]} / {split}')
            seen[r['id']] = split
            for text in [r['question']] + [v['text'] for v in r.get('variants', {}).values()]:
                key = normalize(text)
                if key in texts and texts[key] != r['id']:
                    raise ValueError('Different question groups share original/variant text')
                texts[key] = r['id']


def frozen(work, qualification=False):
    work = Path(work)
    name = 'qualification_seal.json' if qualification else 'seal.json'
    seal = read(work / 'data' / name)
    roles = ('qualification',) if qualification else PARTITIONS
    splits = {s: read(work / 'data' / f'{s}.json') for s in roles}
    check_groups(splits)
    if seal['data_hash'] != digest(splits) or seal['lock_hash'] != file_hash(work / 'lock.json'):
        raise ValueError('Frozen data/configuration changed')
    for relative, expected in seal['inputs'].items():
        if file_hash(work / relative) != expected:
            raise ValueError(f'Frozen review/bank changed: {relative}')
    if any(any(a not in r['variants'] for a in SYNTAX_AXES) for rows in splits.values() for r in rows):
        raise ValueError('Each question requires two reviewed meaning-preserving perturbations')
    return splits, seal


def guard_source(work):
    lock = read(Path(work) / 'lock.json')
    if lock['implementation_hash'] != code_hash():
        raise ValueError('Code changed during this experiment. Restore its source commit or use a new work directory.')
    if lock['config_hash'] != digest(lock['config']):
        raise ValueError('Pinned configuration was edited')
    return lock


def immutable(path, payload):
    path = Path(path)
    if path.exists():
        if digest(read(path)) != digest(payload):
            raise ValueError(f'Existing immutable artifact differs: {path}')
    else:
        write(path, payload)
