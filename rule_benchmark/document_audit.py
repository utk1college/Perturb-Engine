"""Independent export integrity checks; these do not certify meaning equivalence."""
import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from .common import read_rows,write_rows,write_json,normalized,digest,file_hash,code_hash
from .document_engine import apply,numeric_literals,quote_spans
from .lab_inference import dataset_rows

def audit(data,source=None,tokenizer=None):
    data=Path(data);splits,manifest=dataset_rows(data)
    records=[r for values in splits.values() for r in values]
    by_id={r['id']:r for r in records};ownership={};counts={f:[] for f in ('lexical','syntactic')}
    for split,rows in splits.items():
        assert 1000<=len(rows)<=9999,(split,len(rows))
        for row in rows:
            text=row['source_context'] or row['original_question']
            assert row['context']==''
            prefix='Passage:\n' if row['source_context'] else ''
            suffix='\n\n'+row['original_question'] if prefix else ''
            assert row['question']==prefix+text+suffix
            assert row['document_id']==digest(normalized(text))
            assert row['source_role'] in {'train','validation','test'}
            assert row['source_role']=='train' or row['source_role']==split
            if row['document_id'] in ownership:assert ownership[row['document_id']]==split
            ownership[row['document_id']]=split
            for family in counts:
                edits=sorted(row['edit_trace'][family],key=lambda e:e['start'])
                assert len(edits)>=(3 if family=='lexical' else 2)
                assert family!='lexical' or len({e['rule'] for e in edits})>=2
                assert sorted({e['rule'] for e in edits})==row['selected_rules'][family]
                for i,e in enumerate(edits):
                    assert 0<=e['start']<e['end']<=len(text)
                    assert text[e['start']:e['end']]==e['before'] and e['before']!=e['after']
                    assert i==0 or edits[i-1]['end']<=e['start']
                rewritten=apply(text,edits)
                assert row['variants'][family]==prefix+rewritten+suffix
                assert numeric_literals(text)==numeric_literals(rewritten)
                for a,b in quote_spans(text):assert text[a:b] in rewritten
                counts[family].append(len(edits))
    matched=0
    if source:
        source=Path(source)
        with (source/'questions.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                raw=json.loads(line)
                if raw['id'] not in by_id:continue
                row=by_id[raw['id']]
                for k in ('choices','answer','source'):assert row[k]==raw[k],(row['id'],k)
                assert row['original_question']==raw['question']
                assert row['source_context']==raw.get('context','')
                assert row['source_role']=={'rule_development':'train','transfer':'test'}.get(raw['role'],raw['role'])
                matched+=1
        assert matched==len(records)
    lengths=[]
    if tokenizer:
        from transformers import AutoTokenizer
        from .experiment import encode
        tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
        for row in records:
            for text in [row['question'],*row['variants'].values()]:
                n=len(encode(tok,row,text))+2
                assert n<=4096,(row['id'],n)
                lengths.append(n)
    report={'status':'passed','split_originals':{s:len(r) for s,r in splits.items()},
            'originals':len(records),'rewrites':2*len(records),'total_views':3*len(records),
            'distinct_documents':len(ownership),'source_records_verified':matched if source else None,
            'split_hashes':manifest['files'],'audit_code_hash':code_hash(),
            'edit_counts':{f:{'minimum':min(v),'median':statistics.median(v),'mean':statistics.mean(v),'maximum':max(v)} for f,v in counts.items()},
            'input_scope':dict(Counter(r['input_scope'] for r in records)),
            'tokenizer_check':{'tokenizer':str(tokenizer),'prompts':len(lengths),'maximum_with_answer_reserve':max(lengths),'cap':4096} if tokenizer else None,
            'checks':['exactly three experimental splits','both distinct rewrites for every question','unique IDs and no cross-split full-text or passage overlap','edit replay and numeric/quoted-text preservation','original source choices and labels unchanged' if source else 'source matching not requested'],
            'independent_semantic_review':False,'model_evaluation_performed':False}
    write_json(data/'audit.json',report)
    # Review examples are a sample of the existing splits, never a fourth split.
    sample=random.Random(20261029).sample(sorted(records,key=lambda r:r['id']),10)
    write_rows(data/'sample_questions.jsonl',sample)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--source');p.add_argument('--tokenizer')
    a=p.parse_args();audit(a.data,a.source,a.tokenizer)
