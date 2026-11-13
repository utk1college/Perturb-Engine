"""Hardware checks, demo, artifact bundles and verified GitHub Release uploads."""
import gc
import json
import os
import platform
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .common import ROOT, adapter_hash, environment, file_hash, frozen_data, git_sha, read, stamp, write


def preflight(work):
    import torch
    from .learning import cuda_setup
    dtype = cuda_setup()
    # Actual CUDA operations exercise the installed wheel, not the system toolkit.
    x = torch.randn((1024, 1024), device='cuda', dtype=dtype)
    y = x @ x.T
    if not torch.isfinite(y).all():
        raise RuntimeError('CUDA matrix smoke test failed')
    import bitsandbytes as bnb
    layer = bnb.nn.Linear4bit(64, 32, compute_dtype=dtype, quant_type='nf4').cuda()
    if not torch.isfinite(layer(torch.randn(2, 64, device='cuda', dtype=dtype))).all():
        raise RuntimeError('bitsandbytes NF4 smoke test failed')
    props = torch.cuda.get_device_properties(0)
    info = {**environment(), 'created': stamp(), 'torch_cuda': torch.version.cuda,
            'gpu': props.name, 'vram_bytes': props.total_memory, 'compute_dtype': str(dtype),
            'logical_cpus': os.cpu_count(), 'free_disk_bytes': shutil.disk_usage(Path(work).resolve().anchor).free,
            'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True)}
    write(Path(work) / 'preflight.json', info)
    print(json.dumps({k: info[k] for k in ('gpu', 'vram_bytes', 'compute_dtype', 'torch_cuda', 'logical_cpus', 'free_disk_bytes')}, indent=2))


def demo(work, model, seed, question_id):
    work = Path(work)
    splits, _ = frozen_data(work)
    for arm in ('base', 'augmented'):
        path = work / 'evaluations' / (f'final-{model}-base.json' if arm == 'base' else f'final-{model}-augmented-{seed}.json')
        file = read(path)
        if not file['complete']:
            raise ValueError('Demo requires completed evaluation')
        chosen = next((r for r in splits['test'] if r['id'] == question_id), None) if question_id else splits['test'][0]
        if chosen is None:
            raise ValueError('Unknown question ID')
        print('\nCACHED FINAL EVALUATION:', model, arm)
        print(chosen['question'])
        print('Choices:', chosen['choices'], 'Gold:', chosen['answer'])
        for r in file['results']:
            if r['id'] == chosen['id']:
                text = chosen['question'] if r['axis'] == 'original' else chosen['variants'][r['axis']]['text']
                print(r['axis'], text, '\n prediction=', r['answer'], 'correct=', r['correct'])
    print('\nFor live user-entered questions run: python -m phase2.live --work', work, '--model', model, '--seed', seed)


def package(work):
    work = Path(work)
    frozen_data(work)
    if not (work / 'reports/statistics.json').is_file():
        raise ValueError('Generate the final report before packaging')
    protocol = read(work / 'final_protocol.json')
    folder = work / 'bundles'
    folder.mkdir(exist_ok=True)
    bundles = {}
    results_path = folder / 'results.zip'
    with zipfile.ZipFile(results_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if not p.is_file() or any(part in ('bundles', 'checkpoints', 'adapter', 'verified') for part in p.relative_to(work).parts):
                continue
            z.write(p, str(p.relative_to(work)))
        for p in sorted((ROOT / 'phase2').rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p, 'source/phase2/' + str(p.relative_to(ROOT / 'phase2')))
    bundles['results.zip'] = file_hash(results_path)
    for model in protocol['models']:
        for arm in ('clean', 'augmented'):
            for seed in protocol['seeds']:
                run_id = f'final-{model}-{arm}-{seed}'
                adapter = work / 'runs' / run_id / 'adapter'
                adapter_hash(adapter)
                target = folder / (run_id + '.zip')
                with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
                    for p in sorted(adapter.iterdir()):
                        if p.is_file():
                            z.write(p, 'adapter/' + p.name)
                    z.write(work / 'runs' / run_id / 'manifest.json', 'manifest.json')
                bundles[target.name] = file_hash(target)
    write(folder / 'checksums.json', bundles)
    print('Packaged', len(bundles), 'bundles in', folder)


def verify_bundles(work):
    work = Path(work)
    hashes = read(work / 'bundles/checksums.json')
    for name, expected in hashes.items():
        path = work / 'bundles' / name
        if file_hash(path) != expected:
            raise ValueError(f'Bundle checksum mismatch: {name}')
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f'Corrupt ZIP member: {bad}')
    print('All bundle hashes and ZIP members verified.')


def publish(work, repo, tag):
    work = Path(work)
    verify_bundles(work)
    token = os.environ.get('GH_TOKEN')
    if not token:
        raise ValueError('Set temporary GH_TOKEN in this PowerShell session')
    if len(repo.split('/')) != 2:
        raise ValueError('Repository must be owner/name')
    api = 'https://api.github.com/repos/' + repo
    def request(url, method='GET', data=None, binary=False):
        headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
                   'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'Perturb-Engine-Phase2'}
        if data is not None:
            headers['Content-Type'] = 'application/octet-stream' if binary else 'application/json'
            if not binary:
                data = json.dumps(data).encode()
        req = urllib.request.Request(url, headers=headers, data=data, method=method)
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.load(response)
    # A draft may not be returned by the tag endpoint; list releases for resume.
    releases = request(api + '/releases?per_page=100')
    release = next((r for r in releases if r['tag_name'] == tag), None)
    if release is None:
        release = request(api + '/releases', 'POST', {'tag_name': tag, 'target_commitish': git_sha(),
                'name': 'Phase 2 controlled QLoRA experiment', 'draft': True,
                'body': 'Frozen protocol, raw predictions, reports, and adapter bundles. Verify checksums.json before loading.'})
    hashes = read(work / 'bundles/checksums.json')
    paths = [work / 'bundles' / name for name in hashes] + [work / 'bundles/checksums.json']
    verified = {}
    for path in paths:
        asset = next((a for a in release['assets'] if a['name'] == path.name), None)
        if asset is None:
            url = release['upload_url'].split('{')[0] + '?name=' + urllib.parse.quote(path.name)
            asset = request(url, 'POST', path.read_bytes(), binary=True)
        # Download via authenticated API, stream locally, then compare actual bytes.
        req = urllib.request.Request(asset['url'], headers={'Authorization': 'Bearer ' + token,
                 'Accept': 'application/octet-stream', 'User-Agent': 'Perturb-Engine-Phase2'})
        target = work / 'verified' / path.name
        target.parent.mkdir(exist_ok=True)
        class SafeRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, request, fp, code, msg, headers, newurl):
                redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
                if redirected is not None and urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(request.full_url).hostname:
                    redirected.remove_header('Authorization')
                return redirected
        opener = urllib.request.build_opener(SafeRedirect())
        with opener.open(req, timeout=600) as response, target.open('wb') as f:
            shutil.copyfileobj(response, f)
        if file_hash(target) != file_hash(path):
            raise ValueError(f'Remote download verification failed: {path.name}. Existing assets will not be overwritten.')
        verified[path.name] = file_hash(target)
    request(api + '/releases/' + str(release['id']), 'PATCH', {'draft': False})
    write(work / 'upload_receipt.json', {'verified_at': stamp(), 'repo': repo, 'tag': tag,
          'release_url': release['html_url'], 'git_sha': git_sha(), 'verified_assets': verified})
    print('Uploaded and downloaded verified artifacts:', release['html_url'])
