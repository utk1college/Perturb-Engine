import concurrent.futures as cf
import hashlib,json,requests
from pathlib import Path

OUT=Path('scratch/openended-audit-20261029');OUT.mkdir(exist_ok=True)
def save(path,data):
    path=OUT/path;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    return {'path':str(path),'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
def fetch(url,path):
    r=requests.get(url,timeout=90);r.raise_for_status()
    return save(Path(path),r.content)
def hf(repo):
    r=requests.get('https://huggingface.co/api/datasets/'+repo,timeout=60);r.raise_for_status();m=r.json()
    dest=repo.replace('/','__');save(Path(dest)/'api.json',r.content)
    names=[x['rfilename'] for x in m['siblings']]
    wanted=[n for n in names if (n.endswith('.parquet') and ('open_question' in n if 'LEXam' in repo else True)) or n in {'README.md','LICENSE','LICENSE_DATA'}]
    if repo=='cmalaviya/expertqa':wanted=[n for n in names if n.endswith('.json') or n=='README.md']
    files=[]
    for n in wanted:
        try:files.append(fetch(f'https://huggingface.co/datasets/{repo}/resolve/{m["sha"]}/{n}',Path(dest)/n))
        except Exception as e:files.append({'file':n,'error':str(e)})
    return {'repo':repo,'revision':m['sha'],'files':files,'all_files':names}
def squality():
    repo='nyu-mll/SQuALITY'
    r=requests.get(f'https://api.github.com/repos/{repo}/commits/main',timeout=60);r.raise_for_status();sha=r.json()['sha']
    r=requests.get(f'https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1',timeout=60);r.raise_for_status()
    names=[x['path'] for x in r.json()['tree'] if x['type']=='blob']
    wanted=[n for n in names if n.startswith('data/v1-3/txt/') and n.endswith('.jsonl') or n in {'README.md','data/LICENSE'}]
    files=[fetch(f'https://raw.githubusercontent.com/{repo}/{sha}/{n}',Path('squality')/n) for n in wanted]
    return {'repo':repo,'revision':sha,'files':files,'all_files':names}
if __name__=='__main__':
    tasks=[('lexam',lambda:hf('LEXam-Benchmark/LEXam')),('qasper',lambda:hf('allenai/qasper')),('expertqa',lambda:hf('cmalaviya/expertqa')),('squality',squality)]
    results={}
    with cf.ThreadPoolExecutor(max_workers=4) as p:
        futures={p.submit(fn):key for key,fn in tasks}
        for f in cf.as_completed(futures):
            key=futures[f]
            try:results[key]=f.result();print(key,'downloaded',len(results[key]['files']),'files',flush=True)
            except Exception as e:results[key]={'error':str(e)};print(key,'ERROR',str(e),flush=True)
    (OUT/'download_manifest.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
