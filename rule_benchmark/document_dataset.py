"""Build a three-split complete document perturbation dataset from pinned sources."""
import argparse
import json
import re
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from .common import normalized,digest,file_hash,read_json,write_json,write_rows,code_hash
from .document_engine import DocumentEngine,numeric_literals
from .sources import source_issue
from .build import history_questions
from .lab_inference import dataset_rows

ENGINE=None
def initialize():
    global ENGINE
    ENGINE=DocumentEngine()

def transform(item):
    key,text=item
    try:
        result,reason=ENGINE.generate(text)
        return key,result,reason
    except Exception as error:
        return key,None,'ERROR:'+repr(error)

def sensitive_question(question):
    return bool(re.search(r'\b(?:underlined|italicized|paragraph|paragraphs|word|words|phrase|expression|pronoun|sentence|sentences|line|lines|tone|style|rhym\w*|spelling|grammar)\b|["“”]',question,re.I))

def build(source,output,workers=4,minimum=1000,train_cap=6000):
    source,output=Path(source),Path(output)
    if output.exists():raise FileExistsError(output)
    lock=read_json(source/'manifest.json')
    if file_hash(source/'questions.jsonl')!=lock['questions_sha256']:raise ValueError('Source pool hash mismatch')
    output.mkdir(parents=True)
    config=read_json(Path(__file__).parent/'build_config.json')
    historical,history_hashes=history_questions(config['history'])
    texts={}; buckets=defaultdict(list); reasons=Counter(); source_roles=defaultdict(set)
    with (source/'questions.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            row['role']={'rule_development':'train','transfer':'test'}.get(row['role'],row['role'])
            if row['role'] not in {'train','validation','test'}:raise ValueError('Unknown source role')
            text=row.get('context') or row['question']
            key=digest(text)
            source_roles[digest(normalized(text))].add(row['role'])
            if normalized(row['question']) in historical:
                reasons['historical_question']+=1;continue
            if source_issue(row):reasons['source_issue']+=1;continue
            if row.get('context') and sensitive_question(row['question']):reasons['surface_form_question']+=1;continue
            if '_' in text or '\ufffd' in text:reasons['blank_or_encoding']+=1;continue
            if len(text.split())<40:reasons['short_input']+=1;continue
            if len(text.split())>900:reasons['input_resource_budget']+=1;continue
            # Source contexts are preserved for grouping; rendered views contain
            # the passage, so the existing scorer consumes every rewritten word.
            texts[key]=text; buckets[key].append(row)
    blocked={k for k,v in source_roles.items() if len(v)>1}
    for key in list(texts):
        if digest(normalized(texts[key])) in blocked:
            texts.pop(key,None); buckets.pop(key,None)
    print(f'Processing {len(texts)} distinct input documents',flush=True)
    eligible=[]; errors=[]; rules=Counter(); completed=0
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for key,result,reason in pool.map(transform,sorted(texts.items()),chunksize=16):
            completed+=1
            if reason:
                reasons[reason]+=1
                if reason.startswith('ERROR:'):errors.append({'document':key,'error':reason})
            else:
                for row in buckets[key]:
                    prefix='Passage:\n' if row.get('context') else ''
                    suffix='\n\n'+row['question'] if row.get('context') else ''
                    original=prefix+texts[key]+suffix
                    variants={f:prefix+result[f]+suffix for f in ('lexical','syntactic')}
                    # All choices are checked symmetrically; reference answer
                    # never enters transformation or selection.
                    option_leak=False
                    for choice in row['choices']:
                        c=' '+normalized(choice)+' '
                        if c.strip() and any(c in ' '+normalized(v)+' ' and c not in ' '+normalized(original)+' ' for v in variants.values()):option_leak=True
                    if option_leak:reasons['new_option_text']+=1;continue
                    if any(numeric_literals(original)!=numeric_literals(v) for v in variants.values()):raise ValueError('Literal mismatch')
                    record={**row,'source_role':row['role'],'original_question':row['question'],
                            'source_context':row.get('context',''),'context':'','question':original,'variants':variants,
                            'document_id':digest(normalized(texts[key])),'input_scope':'passage' if row.get('context') else 'question',
                            'selected_rules':{f:sorted({e['rule'] for e in result['edits'][f]}) for f in ('lexical','syntactic')},
                            'edit_trace':result['edits'],'review_status':'automatically_screened_not_independently_reviewed'}
                    if row['source']['repo']=='ehovy/race':record['subject']='reading_comprehension'
                    eligible.append(record)
            if completed%1000==0:print(f'Documents {completed}/{len(texts)}; complete question groups {len(eligible)}',flush=True)
    if errors:
        write_rows(output/'generation_errors.jsonl',errors)
        raise ValueError('Resolve generation errors before release')
    # Preserve completed transformations before allocation/export so a later
    # packaging failure never requires repeating the expensive NLP stage.
    write_rows(output/'complete_candidates.jsonl',eligible)
    return finalize(eligible,output,source,history_hashes,reasons,minimum,train_cap)

def finalize(eligible,output,source,history_hashes,reasons,minimum=1000,train_cap=6000):
    output,source=Path(output),Path(source)
    rules=Counter()
    # Template duplicates ignore numerical substitutions in otherwise identical
    # stems. Original passage identity groups all its questions.
    seen=set(); deduped=[]; clusters=defaultdict(list)
    for row in sorted(eligible,key=lambda r:digest(['selection',r['id']])):
        signature=re.sub(r'\d+(?:[.,]\d+)*','#',normalized(row['question']))
        if signature in seen:reasons['numeric_template_duplicate']+=1;continue
        seen.add(signature);deduped.append(row);clusters[row['document_id']].append(row)
    # Keep all questions sharing a document in one experimental split. Official
    # test/validation never enter training; deterministic training holdouts fill
    # evaluation deficits before any model results exist.
    assignment={}; split_rows={s:[] for s in ('train','validation','test')}
    train_clusters=[]
    for key,group in sorted(clusters.items(),key=lambda kv:digest(['allocation',kv[0]])):
        roles={r['source_role'] for r in group}
        if len(roles)!=1:raise ValueError('Mixed source split cluster')
        role=next(iter(roles))
        if role=='train':train_clusters.append((key,group))
        elif len(split_rows[role])<minimum:
            assignment[key]=role;split_rows[role].extend(group)
    for role in ('validation','test'):
        while len(split_rows[role])<minimum and train_clusters:
            key,group=train_clusters.pop(0);assignment[key]=role;split_rows[role].extend(group)
    for key,group in train_clusters:
        if len(split_rows['train'])+len(group)>train_cap:continue
        assignment[key]='train';split_rows['train'].extend(group)
    counts={s:len(v) for s,v in split_rows.items()}
    if any(n<minimum or n>9999 for n in counts.values()):
        write_json(output/'insufficient_coverage.json',{'counts':counts,'eligible':len(deduped),'reasons':dict(reasons)})
        write_rows(output/'complete_candidates.jsonl',deduped)
        raise ValueError(f'Coverage requirement not met: {counts}; no release declared')
    for role,rows in split_rows.items():
        for row in rows:row['role']=role
        write_rows(output/f'{role}.jsonl',sorted(rows,key=lambda r:r['id']))
    selected=[r for rows in split_rows.values() for r in rows]
    for r in selected:
        for f in ('lexical','syntactic'):rules.update(e['rule'] for e in r['edit_trace'][f])
    manifest={'status':'rule-generated document perturbations; automatically screened; independent item review incomplete',
              'schema':'original plus exactly one lexical and one syntactic full-input view',
              'split_originals':counts,'files':{s+'.jsonl':file_hash(output/(s+'.jsonl')) for s in split_rows},
              'code_hash':code_hash(),'source_manifest_sha256':file_hash(source/'manifest.json'),
              'history_files':history_hashes,'generation_errors':0,'rejections':dict(reasons),
              'strength_definition':{'lexical':'at least three substitutions from at least two rule types','syntactic':'at least two sentence-level structural transformations'},
              'rule_counts':dict(rules),'source_counts':dict(Counter(r['source']['repo'] for r in selected)),
              'source_role_to_experimental_role':dict(Counter(r['source_role']+' -> '+r['role'] for r in selected)),
              'document_counts':{s:len({r['document_id'] for r in rows}) for s,rows in split_rows.items()},
              'subject_counts':dict(Counter(r['subject'] for r in selected)),
              'limitations':['No guaranteed accuracy drop','Parser checks do not prove semantic equivalence','Questions sharing a passage require clustered uncertainty','Passage rewrites are a changed input perturbation protocol','All selected records remain candidates until independent review']}
    write_json(output/'manifest.json',manifest)
    dataset_rows(output)
    # Explicit passage/text disjointness is needed because passage content is
    # rendered inside question for compatibility with the existing scorer.
    ownership={}
    for row in selected:
        for k in [row['document_id']]+[digest(normalized(t)) for t in [row['question'],*row['variants'].values()]]:
            if k in ownership and ownership[k]!=row['role']:raise ValueError('Cross-split overlap')
            ownership[k]=row['role']
    print(json.dumps({'complete':True,'split_originals':counts,'sources':manifest['source_counts']},indent=2),flush=True)

def refresh(cache,source,output,workers=4,minimum=1000,train_cap=6000):
    """Re-screen a previous successful candidate pool with the current engine.

    This is a candidate-restricted rebuild, not a claim to exhaust a new source
    pool. Both variants are regenerated from original text, never old rewrites.
    """
    from .common import read_rows
    output,source,cache=Path(output),Path(source),Path(cache)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    lock=read_json(source/'manifest.json')
    if file_hash(source/'questions.jsonl')!=lock['questions_sha256']:raise ValueError('Source pool hash mismatch')
    rows=read_rows(cache);buckets=defaultdict(list);texts={};reasons=Counter();eligible=[]
    for row in rows:
        text=row.get('source_context') or row['original_question']
        key=digest(text)
        if digest(normalized(text))!=row['document_id']:raise ValueError('Cached original identity mismatch')
        texts[key]=text;buckets[key].append(row)
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for index,(key,result,reason) in enumerate(pool.map(transform,sorted(texts.items()),chunksize=8),1):
            if reason:
                if reason.startswith('ERROR:'):raise RuntimeError(reason)
                reasons[reason]+=len(buckets[key]);continue
            for row in buckets[key]:
                prefix='Passage:\n' if row.get('source_context') else ''
                suffix='\n\n'+row['original_question'] if prefix else ''
                row['question']=prefix+texts[key]+suffix
                variants={f:prefix+result[f]+suffix for f in ('lexical','syntactic')}
                if any(' '+normalized(c)+' ' in ' '+normalized(v)+' ' and ' '+normalized(c)+' ' not in ' '+normalized(row['question'])+' ' for c in row['choices'] if normalized(c) for v in variants.values()):
                    reasons['new_option_text']+=1;continue
                row.update(variants=variants,edit_trace=result['edits'],selected_rules={f:sorted({e['rule'] for e in result['edits'][f]}) for f in variants})
                eligible.append(row)
            if index%250==0:print(f'Re-screened {index}/{len(texts)} documents; {len(eligible)} complete groups',flush=True)
    _,history_hashes=history_questions(read_json(Path(__file__).parent/'build_config.json')['history'])
    write_json(output/'build_provenance.json',{'method':'current engine regenerated both views from originals in prior successful candidate pool','candidate_cache_sha256':file_hash(cache),'candidate_count':len(rows),'source_manifest':lock})
    finalize(eligible,output,source,history_hashes,reasons,minimum,train_cap)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--minimum',type=int,default=1000);p.add_argument('--train-cap',type=int,default=6000)
    p.add_argument('--refresh-cache',help='Regenerate only the originals in an existing complete candidate JSONL')
    a=p.parse_args()
    if a.refresh_cache:refresh(a.refresh_cache,a.source,a.output,a.workers,a.minimum,a.train_cap)
    else:build(a.source,a.output,a.workers,a.minimum,a.train_cap)
