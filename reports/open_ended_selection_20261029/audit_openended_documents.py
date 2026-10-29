import concurrent.futures as cf,json,re,requests
from pathlib import Path
from audit_openended_sources import OUT,fetch,save

def qasper():
    lock=json.loads((OUT/'download_manifest.json').read_text())['qasper']
    repo=lock['repo'];sha=lock['revision']
    r=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{sha}/qasper.py',timeout=60);r.raise_for_status()
    save(Path('allenai__qasper/qasper.py'),r.content)
    urls=re.findall(r'https?://[^\s\"\'<>]+',r.text)
    print('QASPER_URLS',urls,flush=True)
    return urls
def ap():
    files=[]
    for subject in ('biology','psychology','macroeconomics','united-states-history'):
        url=f'https://apcentral.collegeboard.org/courses/ap-{subject}/exam/past-exam-questions'
        r=requests.get(url,timeout=60);r.raise_for_status()
        links=sorted(set(re.findall(r'(?:https://apcentral.collegeboard.org)?(/media/pdf/[^\"\s<>]+\.pdf)',r.text)))
        wanted=[n for n in links if re.search(r'/ap25-(?:sg|frq)-',n)]
        for link in wanted[:6]:
            files.append(fetch('https://apcentral.collegeboard.org'+link,Path('official')/subject/link.rsplit('/',1)[-1]))
        print('AP',subject,wanted,flush=True)
    return files
def cbse():
    files=[]
    for subject in ('Biology','Chemistry','History','Economics','BusinessStudies','PoliticalScience','EnglishCore'):
        for kind in ('SQP','MS'):
            url=f'https://cbseacademic.nic.in/web_material/SQP/ClassXII_2025_26/{subject}-{kind}.pdf'
            try:files.append(fetch(url,Path('official/cbse')/f'{subject}-{kind}.pdf'))
            except Exception as e:files.append({'url':url,'error':str(e)})
    return files
if __name__=='__main__':
    results={}
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        fs={pool.submit(fn):name for name,fn in [('ap',ap),('cbse',cbse),('qasper_urls',qasper)]}
        for f in cf.as_completed(fs):
            k=fs[f]
            try:results[k]=f.result()
            except Exception as e:results[k]={'error':str(e)}
    (OUT/'document_manifest.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
