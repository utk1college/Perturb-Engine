import json,re,statistics,hashlib
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
BASE=Path('scratch/openended-audit-20261029')
def words(t):return len(str(t or '').split())
def norm(t):return ' '.join(re.findall(r'\w+',str(t).casefold()))
def lengths(values):
    v=sorted(words(s) for s in values)
    return {'n':len(v),'min':min(v),'median':statistics.median(v),'p90':v[int((len(v)-1)*.9)],'max':max(v)} if v else {}
def profile(rows):
    return {'questions':len(rows),'question_words':lengths([r['question'] for r in rows]),'answer_words':lengths([r['answer'] for r in rows]),
            'question_ge_40_words':sum(words(r['question'])>=40 for r in rows),
            'answer_ge_80_words':sum(words(r['answer'])>=80 for r in rows),
            'both_question_ge_40_answer_ge_80':sum(words(r['question'])>=40 and words(r['answer'])>=80 for r in rows),
            'missing_question':sum(not str(r['question'] or '').strip() for r in rows),'missing_answer':sum(not str(r['answer'] or '').strip() for r in rows),
            'repeated_normalized_stems_not_necessarily_duplicate_tasks':len(rows)-len({norm(r['question']) for r in rows})}
if __name__=='__main__':
    result={'measurement':'Whitespace word counts; 40/80 word bins are descriptive diagnostics, not semantic eligibility decisions.'}
    lex=[]
    for p in (BASE/'LEXam-Benchmark__LEXam').rglob('*.parquet'):
        split=p.name.split('-')[0];lex.extend({**r,'split':split} for r in pq.read_table(p).to_pylist())
    result['lexam']={'all':profile(lex),'english':profile([r for r in lex if r['language']=='en']),
        'language_counts':dict(Counter(r['language'] for r in lex)),
        'english_by_split':dict(Counter(r['split'] for r in lex if r['language']=='en')),
        'english_courses':dict(Counter(r['course'] for r in lex if r['language']=='en'))}
    sq=[];docs=[];splits=Counter();meta=[]
    for p in (BASE/'squality/data/v1-3/txt').glob('*.jsonl'):
        for line in p.read_text(encoding='utf-8').splitlines():
            r=json.loads(line);docs.append(r['document']);splits[p.stem]+=len(r['questions']);meta.append(r['metadata'])
            for q in r['questions']:
                sq.append({'question':q['question_text'],'answer':q['responses'][0]['response_text'],'reference_count':len(q['responses'])})
    result['squality']={'questions':profile(sq),'document_words':lengths(docs),'split_questions':dict(splits),
        'reference_counts':dict(Counter(r['reference_count'] for r in sq)),
        'plot_template_questions':sum(norm(r['question'])==norm('What is the plot of the story?') for r in sq),
        'all_reference_words':lengths([z['response_text'] for p in (BASE/'squality/data/v1-3/txt').glob('*.jsonl') for line in p.read_text(encoding='utf-8').splitlines() for q in json.loads(line)['questions'] for z in q['responses']])}
    ex={}
    for prefix in ('domain','rand'):
        rows=[]
        for p in (BASE/'cmalaviya__expertqa').glob(prefix+'_lfqa_*.json'):
            for line in p.read_text(encoding='utf-8').splitlines():
                if line.strip():rows.append(json.loads(line))
        ex[prefix]=profile(rows)
    result['expertqa']=ex
    qa=[];types=Counter();long_free=0;free_count=0
    for p in (BASE/'allenai__qasper').glob('qasper-*-v0.3.json'):
        papers=json.loads(p.read_text(encoding='utf-8'))
        for paper in papers.values():
            for q in paper['qas']:
                answers=[a['answer'] for a in q['answers']]
                free=[a.get('free_form_answer','') for a in answers if a.get('free_form_answer')]
                types.update('unanswerable' if a.get('unanswerable') else 'free_form' if a.get('free_form_answer') else 'extractive' if a.get('extractive_spans') else 'yes_no' for a in answers)
                free_count+=bool(free);long_free+=any(words(a)>=80 for a in free)
                qa.append({'question':q['question'],'answer':max(free,key=words) if free else ''})
    result['qasper']={'all_questions':len(qa),'questions_with_any_free_form_reference':free_count,'questions_with_free_form_reference_ge_80_words':long_free,
        'free_form_questions':profile([r for r in qa if r['answer']]),'annotation_types':dict(types)}
    (BASE/'record_profiles.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
