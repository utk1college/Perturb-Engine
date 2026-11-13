"""Preserve raw observations, manifests, review decisions and usable adapters."""
import zipfile
from pathlib import Path

from phase2.common import ROOT, adapter_hash, file_hash, read, write
from phase2.operations import publish as publish_release, verify_bundles
from .common import ARMS, SYNTAX_AXES, frozen, guard_source


def publish(work, repo, tag):
    from .common import code_hash
    guard_source(work)
    _, seal = frozen(work)
    protocol = read(Path(work) / 'final_protocol.json')
    if protocol['data_hash'] != seal['data_hash'] or protocol['code_hash'] != code_hash():
        raise ValueError('Source/data changed after final results')
    publish_release(work, repo, tag)


def package(work):
    work = Path(work)
    cfg = guard_source(work)['config']
    frozen(work)
    if not (work / 'reports/statistics.json').exists():
        raise ValueError('Complete final reports before packaging')
    folder = work / 'bundles'
    folder.mkdir(exist_ok=True)
    hashes = {}
    path = folder / 'results.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file() and not set(p.relative_to(work).parts).intersection({'bundles', 'verified', 'adapter', 'checkpoints'}):
                z.write(p, p.relative_to(work).as_posix())
        for module in ('phase2', 'phase2_v3'):
            for p in sorted((ROOT / module).rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts:
                    z.write(p, 'source/' + p.relative_to(ROOT).as_posix())
    hashes[path.name] = file_hash(path)
    # Preserve the earlier negative development experiment on GitHub as well.
    previous = work.parent / 'phase2_artifacts_v2'
    if (previous / 'data/seal.json').exists():
        from phase2.common import frozen_data
        frozen_data(previous)
        path = folder / 'previous-v2-results.zip'
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in sorted(previous.rglob('*')):
                if p.is_file() and not set(p.relative_to(previous).parts).intersection({'bundles', 'verified', 'adapter', 'checkpoints'}):
                    z.write(p, p.relative_to(previous).as_posix())
        hashes[path.name] = file_hash(path)
        selection = previous / 'selections/qwen.json'
        if selection.exists():
            for arm, spec in read(selection)['arms'].items():
                # Historical checkpoint path may be absolute on the lab or repository-relative.
                cp = Path(spec['selected']['checkpoint'])
                cp = cp if cp.is_absolute() else ROOT / cp
                if adapter_hash(cp) != spec['selected']['checkpoint_hash']:
                    raise ValueError('Historical selected v2 checkpoint changed')
                path = folder / f'previous-v2-qwen-{arm}-selected.zip'
                with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
                    for p in sorted(cp.iterdir()):
                        if p.is_file():
                            z.write(p, p.name)
                hashes[path.name] = file_hash(path)
    for model in cfg['models']:
        for arm in ARMS:
            for seed in cfg['seeds']:
                run_id = f'final-{model}-{arm}-{seed}'
                adapter = work / 'runs' / run_id / 'adapter'
                adapter_hash(adapter)
                path = folder / f'{run_id}.zip'
                with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
                    for p in sorted(adapter.iterdir()):
                        if p.is_file():
                            z.write(p, 'adapter/' + p.name)
                    z.write(work / 'runs' / run_id / 'manifest.json', 'manifest.json')
                hashes[path.name] = file_hash(path)
    write(folder / 'checksums.json', hashes)
    verify_bundles(work)
    print('Packaged results, all final adapters and any retained v2 results:', folder, flush=True)


def demo(work, model, seed, question_id=None, live=False):
    work = Path(work)
    guard_source(work)
    splits, _ = frozen(work)
    record = next((r for r in splits['test'] if r['id'] == question_id), None) if question_id else splits['test'][0]
    if record is None:
        raise ValueError('Unknown question ID')
    print('Question:', record['question'])
    print('Choices:', record['choices'], 'Gold:', record['answer'])
    for axis in SYNTAX_AXES:
        print(axis, record['variants'][axis]['text'])
    for arm in ('base', 'consistency'):
        if live:
            import gc
            import torch
            from phase2.learning import load, predict_batch
            adapter = None if arm == 'base' else work / 'runs' / f'final-{model}-{arm}-{seed}' / 'adapter'
            loaded, tokenizer = load(work, model, adapter=adapter)
            try:
                values = predict_batch(loaded, tokenizer, [(record, a) for a in ('original',) + SYNTAX_AXES])
                print('LIVE', arm, list(zip(('original',) + SYNTAX_AXES, [v['answer'] for v in values])))
            finally:
                del loaded, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
        else:
            file = read(work / 'evaluations' / f'final-{model}-{arm}-{0 if arm == "base" else seed}-test.json')
            if not file['complete']:
                raise ValueError('Demo evaluation is incomplete')
            print('CACHED', arm, [(r['axis'], r['answer'], r['correct']) for r in file['results'] if r['id'] == record['id']])
