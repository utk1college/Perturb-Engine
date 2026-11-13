"""Small, dependency-free integrity primitives."""
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LETTERS = 'ABCD'
PROMPT_VERSION = 'chat-mcq-v1'
PARSER_VERSION = 'strict-letter-v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def git_sha():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                   text=True).strip()


def code_hash():
    files = sorted((ROOT / 'phase2').glob('*.py')) + sorted((ROOT / 'src').glob('*.py'))
    files.append(ROOT / 'phase2/requirements.txt')
    return digest({str(p.relative_to(ROOT)): file_hash(p) for p in files})


def normalize(text):
    return re.sub(r'\s+', ' ', str(text).casefold()).strip()


def record_id(question):
    return digest(normalize(question))


def validate_record(r):
    if not isinstance(r.get('question'), str) or not r['question'].strip():
        raise ValueError('Empty question')
    if len(r.get('choices', [])) != 4 or any(not str(c).strip() for c in r['choices']):
        raise ValueError('Exactly four nonempty choices required')
    if r.get('answer') not in LETTERS or len(r['answer']) != 1:
        raise ValueError('Answer must be one of A/B/C/D')
    if r.get('id') != record_id(r['question']):
        raise ValueError('Question identity changed')


def assert_disjoint(splits):
    seen = set()
    for name, records in splits.items():
        local = [r['id'] for r in records]
        if len(local) != len(set(local)) or seen.intersection(local):
            raise ValueError(f'Duplicate question group in {name}')
        for r in records:
            validate_record(r)
        seen.update(local)


def messages(record, axis='original'):
    question = record['question'] if axis == 'original' else record['variants'][axis]['text']
    choices = '\n'.join(f'{letter}) {text}' for letter, text in zip(LETTERS, record['choices']))
    return [{'role': 'system', 'content': 'Answer the multiple-choice question. Respond with only the correct letter (A, B, C, or D).'},
            {'role': 'user', 'content': f'Question: {question}\n\n{choices}'}]


def prompt_ids(tokenizer, record, axis='original'):
    return tokenizer.apply_chat_template(messages(record, axis), tokenize=True,
                                         add_generation_prompt=True)


def parse_answer(text):
    match = re.fullmatch(r'\s*([ABCD])\s*[.)]?\s*', text)
    return match.group(1) if match else 'INVALID'


def adapter_hash(path):
    path = Path(path)
    if not (path / 'adapter_model.safetensors').is_file():
        raise ValueError(f'Adapter weights missing: {path}')
    return digest({p.name: file_hash(p) for p in sorted(path.iterdir()) if p.is_file()})


def frozen_data(work):
    work = Path(work)
    seal = read(work / 'data' / 'seal.json')
    splits = {s: read(work / 'data' / f'{s}.json') for s in ('train', 'dev', 'test')}
    if digest(splits) != seal['data_hash']:
        raise ValueError('Frozen data was modified')
    assert_disjoint(splits)
    if file_hash(work / 'lock.json') != seal['lock_hash']:
        raise ValueError('Configuration/model revisions changed after data freeze')
    if file_hash(work / 'data/review.csv') != seal['review_hash']:
        raise ValueError('Review annotations changed after data freeze')
    return splits, seal


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()}
