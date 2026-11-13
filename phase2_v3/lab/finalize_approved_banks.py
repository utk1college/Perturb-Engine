"""Freeze owner-approved, automatically validated v3 main candidate banks.

This is deliberately outside phase2_v3/*.py, whose hash was pinned before
the long lab generation run. It does not invent independent review verdicts.
"""
import argparse
import copy
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from phase2.common import digest, file_hash, normalize, read, validate_record  # noqa: E402
from phase2_v3.common import SYNTAX_AXES, check_groups, frozen, guard_source, immutable  # noqa: E402
from phase2_v3.data import balanced, review_tokenizers, token_budget_ok  # noqa: E402
from phase2_v3.transforms import FAMILIES, VERSION, form_guard  # noqa: E402

ROLES = ('train', 'dev', 'test', 'transfer')
APPROVAL_TEXT = 'I am approving this dataset.'
EXPECTED_BANK_COUNTS = {'train': 2000, 'dev': 400, 'test': 1000, 'transfer': 165}
EXPECTED_FINAL_COUNTS = {'train': 1000, 'dev': 200, 'test': 500, 'transfer': 165, 'qualification': 97}
EXPECTED_INPUT_HASHES = {
    'lock.json': 'ec5b459381d1141923ce82be2262c275acb9598ab614cfcc6019bf03488340b4',
    'data/source_audit.json': 'e4390ff1a881d0508e1840d8448ac1dc1814b474eb019396fccc00a284755f9e',
    'data/train.bank.json': '1e9db5571ef29b7792687f8603d568eaa2f51d46d4f4934057acf93b6326166f',
    'data/dev.bank.json': '89d093f5635bdd43f3bb9cef8fcd46412513cb78a10202c08c2d7e2ad42b8ca0',
    'data/test.bank.json': '5adde86c7eb357d56241f2450da004a1c19e6b24431fcf3fc2f8cd9897d1c6d7',
    'data/transfer.bank.json': '77ab28f73ac773aa17065356db5a54aabd2c3b33eaba5eea8e981cb795033146',
    'data/train_candidate_audit.json': 'a59ad934ca552097a6a419e8c0a804075e848fcd637d0fa887db7f3f2469c014',
    'data/dev_candidate_audit.json': '497470a41850e7454db15f0e2bd0641dee84edb8b4f70227a2bd3a114a9629a1',
    'data/test_candidate_audit.json': '9f3cd7146560ffb661dd8dc0a8e96614882ddef1dcdf20e2ae97b0eb57563cfd',
}


def valid_candidates(record, config):
    """Recheck the recorded automatic gates; do not silently add failed rows."""
    validate_record(record)
    seen = set()
    result = []
    for variant in record['candidates']:
        family, text = variant['family'], variant['text']
        if family not in FAMILIES or not form_guard(record['question'], text, family, record['choices']):
            raise ValueError(f"Stored candidate fails form guard: {record['id']}")
        if variant['candidate_hash'] != digest([record['id'], family, text, VERSION]):
            raise ValueError(f"Candidate hash mismatch: {record['id']}")
        key = normalize(text)
        if key in seen:
            raise ValueError(f"Duplicate candidate text: {record['id']}")
        seen.add(key)
        scores = variant['validation']
        if not (config['semantic_similarity_min'] <= scores['embedding_similarity'] <= config['semantic_similarity_max']
                and min(scores['nli_forward'], scores['nli_backward']) >= config['nli_entailment_min']):
            raise ValueError(f"Stored candidate fails semantic gates: {record['id']}")
        result.append(variant)
    if len(result) < config['minimum_candidates_per_group']:
        raise ValueError(f"Stored bank group lacks candidates: {record['id']}")
    return result


def make_outputs(work, lock, tokenizers):
    config = lock['config']
    pools = read(work / 'data/pools.json')
    outputs, quality, bank_hashes, audit_hashes = {}, {}, {}, {}
    for role in ROLES:
        bank_path = work / 'data' / f'{role}.bank.json'
        bank = read(bank_path)
        bank_hashes[bank_path.relative_to(work).as_posix()] = file_hash(bank_path)
        if len(bank['records']) != EXPECTED_BANK_COUNTS[role]:
            raise ValueError(f'{role}: bank count differs from the owner-approved ZIP')
        if bank['identity'] != digest([lock, VERSION, role, pools[role]]):
            raise ValueError(f'{role}: bank/pool identity mismatch')
        if not 0 <= bank['cursor'] <= len(pools[role]):
            raise ValueError(f'{role}: invalid scan cursor')
        target = min(len(pools[role]), math.ceil(config['sizes'][role] * config['candidate_bank_multiplier']))
        if role != 'transfer' and len(bank['records']) < target:
            raise ValueError(f'{role}: candidate bank did not reach target')
        if role == 'transfer' and bank['cursor'] != len(pools[role]):
            raise ValueError('transfer: source pool has not been exhausted')
        audit_path = work / 'data' / f'{role}_candidate_audit.json'
        if role != 'transfer':
            audit = read(audit_path)
            if audit['candidate_groups'] != len(bank['records']):
                raise ValueError(f'{role}: candidate audit disagrees with bank')
        else:
            audit = {
                'role': role, 'status': 'source_pool_exhausted_before_bank_target',
                'scanned': bank['cursor'], 'pool': len(pools[role]),
                'candidate_groups': len(bank['records']), 'target': target,
                'candidates': sum(len(r['candidates']) for r in bank['records']),
                'rejection_counts': bank['rejection_counts'],
            }
            immutable(audit_path, audit)
        audit_hashes[audit_path.relative_to(work).as_posix()] = file_hash(audit_path)
        eligible = []
        dropped_token_cap = 0
        for record in bank['records']:
            candidates = valid_candidates(record, config)
            first = candidates[0]
            second = next((v for v in candidates[1:] if v['family'] != first['family']), candidates[1])
            result = {key: copy.deepcopy(value) for key, value in record.items() if key != 'candidates'}
            result['variants'] = dict(zip(SYNTAX_AXES, (first, second)))
            if not token_budget_ok(result, tokenizers, config['max_sequence_cap']):
                dropped_token_cap += 1
                continue
            eligible.append(result)
        selected = balanced(eligible, config['seed'])[:config['sizes'][role]]
        if len(selected) < config['minimum_sizes'][role]:
            raise ValueError(f'{role}: only {len(selected)} groups fit both models; minimum {config["minimum_sizes"][role]}')
        if len(selected) != EXPECTED_FINAL_COUNTS[role]:
            raise ValueError(f'{role}: final count differs from approved recovery plan')
        outputs[role] = selected
        quality[role] = {
            'candidate_groups': len(bank['records']), 'retained': len(selected),
            'target': config['sizes'][role], 'minimum': config['minimum_sizes'][role],
            'dropped_for_token_cap': dropped_token_cap,
            'available_not_selected': len(eligible) - len(selected),
            'perturbation_types': dict(Counter(v['family'] for r in selected for v in r['variants'].values())),
            'review_method': 'owner_approved_automatic_validation_without_independent_main_review',
        }
    return outputs, quality, bank_hashes, audit_hashes


def finalize(work):
    work = Path(work)
    if (work / 'data/seal.json').exists():
        splits, seal = frozen(work)
        print('Already frozen:', seal['counts'])
        return
    for relative, expected in EXPECTED_INPUT_HASHES.items():
        if file_hash(work / relative) != expected:
            raise ValueError(f'Input differs from owner-approved ZIP: {relative}')
    lock = guard_source(work)
    if not read(work / 'qualification_gate.json')['accepted']:
        raise ValueError('Qualification decision is not accepted')
    if (work / 'review/main/decisions.json').exists():
        raise ValueError('Main review decisions already exist; do not mix review methods')
    qualification, qualification_seal = frozen(work, qualification=True)
    if len(qualification['qualification']) != EXPECTED_FINAL_COUNTS['qualification']:
        raise ValueError('Qualification count differs from approved recovery plan')
    tokenizers = review_tokenizers(work)
    outputs, quality, bank_hashes, audit_hashes = make_outputs(work, lock, tokenizers)
    outputs.update(qualification)
    check_groups(outputs)

    approval = {
        'method': 'owner_approved_automatic_validation_without_independent_main_review',
        'approval_text': APPROVAL_TEXT,
        'approval_source': 'Direct dataset-owner message in Codex chat on 2026-10-14',
        'automatic_checks': ['question_and_rewrite_form', 'protected_literals', 'answer_option_leakage',
                             'embedding_similarity', 'bidirectional_NLI', 'token_budget'],
        'limitations': ['No independent main Pass 1 or Pass 2 review was performed.',
                        'Automatic checks do not prove the gold choice remains correct.',
                        'Transfer source pool was exhausted; its actual retained count is below the 200 target.'],
        'bank_hashes': bank_hashes,
        'finalizer_sha256': file_hash(Path(__file__)),
    }
    approval_path = work / 'data/main_approval.json'
    quality_path = work / 'data/main_quality.json'
    immutable(approval_path, approval)
    immutable(quality_path, quality)
    for role in ROLES:
        immutable(work / 'data' / f'{role}.json', outputs[role])
    inputs = dict(qualification_seal['inputs'])
    inputs['data/qualification_seal.json'] = file_hash(work / 'data/qualification_seal.json')
    inputs['data/source_audit.json'] = file_hash(work / 'data/source_audit.json')
    inputs.update(bank_hashes)
    inputs.update(audit_hashes)
    inputs['data/main_approval.json'] = file_hash(approval_path)
    inputs['data/main_quality.json'] = file_hash(quality_path)
    seal = {
        'data_hash': digest(outputs), 'lock_hash': file_hash(work / 'lock.json'),
        'inputs': inputs, 'counts': {role: len(rows) for role, rows in outputs.items()},
        'main_review_method': approval['method'],
    }
    immutable(work / 'data/seal.json', seal)
    frozen(work)
    print('Frozen owner-approved automatic candidates:', seal['counts'])
    print('Main review method:', seal['main_review_method'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    finalize(parser.parse_args().work)
