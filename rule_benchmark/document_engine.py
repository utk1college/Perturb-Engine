"""Authored, non-generative transformations over full educational input text.

Sentence-local edits preserve untouched text verbatim. No gold labels enter the
engine. Structural depth is reported explicitly, never inferred from accuracy.
"""
import re
from collections import Counter
import spacy
import lemminflect
from .common import normalized

PHRASES = [
    ('example', r'\bfor example\b', 'for instance'),
    ('example_reverse', r'\bfor instance\b', 'for example'),
    ('contrast', r'\bhowever\b', 'nevertheless'),
    ('contrast_reverse', r'\bnevertheless\b', 'however'),
    ('consequence', r'\btherefore\b', 'consequently'),
    ('consequence_reverse', r'\bconsequently\b', 'therefore'),
    ('concession', r'\beven though\b', 'although'),
    ('concession_expanded', r'\balthough\b', 'even though'),
    ('despite', r'\bin spite of\b', 'despite'),
    ('despite_expanded', r'\bdespite\b', 'in spite of'),
    ('cause', r'\bbecause of\b', 'owing to'),
    ('cause_reverse', r'\bowing to\b', 'because of'),
    ('purpose', r'\bin order to\b', 'to'),
    ('addition', r'\bin addition\b(?! to)', 'additionally'),
    ('addition_reverse', r'\bfurthermore\b', 'moreover'),
    ('addition_reverse2', r'\bmoreover\b', 'furthermore'),
    ('present_time', r'\bnowadays\b', 'these days'),
    ('present_time2', r'\bat present\b', 'currently'),
    ('frequency', r'\bevery day\b', 'each day'),
    ('frequency2', r'\bevery year\b', 'each year'),
    ('frequency3', r'\bevery week\b', 'each week'),
    ('frequency4', r'\bevery month\b', 'each month'),
    ('duration', r'\ball day long\b', 'throughout the day'),
    ('interval', r'\bfrom time to time\b', 'occasionally'),
    ('interval_reverse', r'\boccasionally\b', 'from time to time'),
    ('approximation', r'\bapproximately\b(?=\s+\d)', 'about'),
    ('quantity', r'\ba large number of\b', 'many'),
    ('quantity2', r'\ba great deal of\b', 'much'),
    ('quantity3', r'\ba small number of\b', 'a few'),
    ('extent', r'\bfor the most part\b', 'mostly'),
    ('time_order', r'\bprior to\b', 'before'),
    ('time_order2', r'\bsubsequent to\b', 'after'),
    ('comparison', r'\bin comparison with\b', 'compared with'),
    ('comparison2', r'\bin contrast to\b', 'in contrast with'),
    ('alternative', r'\binstead of\b', 'rather than'),
    ('ability_phrase', r'\bmake use of\b', 'use'),
    ('ability_phrase_past', r'\bmade use of\b', 'used'),
    ('ability_phrase_present', r'\bmakes use of\b', 'uses'),
    ('reason', r'\bfor this reason\b', 'therefore'),
]
# Contexts below constrain argument structure; no unrestricted synonym lookup.
VERBS = {'purchase':'buy', 'buy':'purchase', 'obtain':'get',
         'begin':'start', 'start':'begin', 'attempt':'try', 'try':'attempt',
         'continue':'carry on', 'happen':'occur', 'occur':'happen',
         'allow':'permit', 'permit':'allow', 'understand':'comprehend',
         'comprehend':'understand'}
VOICE = frozenset('absorb carry cause control form measure produce release transport heat cool dissolve destroy detect record observe collect contain cover surround support block build construct write read publish repair clean wash open close invite visit discover find collect use choose select develop invent introduce create paint draw design examine test compare count describe explain organize organise protect rescue save send receive purchase buy sell provide offer move lift drop push pull cut break eat drink watch follow teach learn hold pick plant grow remove add mix combine include divide'.split())
SCOPE = frozenset('all every each any some both either neither no none only always sometimes usually never nobody everyone someone anything everything something most least more less fewer'.split())
PRONOUN_OBJECT = {'i':'me','we':'us','he':'him','she':'her','they':'them','you':'you','it':'it'}
PRONOUN_SUBJECT = {'me':'I','us':'we','him':'he','her':'she','them':'they','you':'you','it':'it'}


def numeric_literals(text):
    return Counter(re.findall(r'\d+(?:[.,]\d+)*|[%°=<>≤≥]',text))


def quote_spans(text):
    spans=[(m.start(),m.end()) for m in re.finditer(r'"[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)\'[^\'\n]+\'(?!\w)',text)]
    # Malformed source quotations are not permission to rewrite quoted speech.
    if text.count('"')%2:spans.append((text.rfind('"'),len(text)))
    return spans


def overlaps(a,b,spans):
    return any(a < y and b > x for x,y in spans)


def apply(text, changes):
    for c in sorted(changes,key=lambda x:x['start'],reverse=True):
        text=text[:c['start']]+c['after']+text[c['end']:]
    return text


class DocumentEngine:
    def __init__(self):
        self.nlp=spacy.load('en_core_web_sm')

    def lexical(self,text,doc):
        blocked=quote_spans(text)+[(e.start_char,e.end_char) for e in doc.ents if e.label_ not in {'DATE','TIME','CARDINAL','QUANTITY','PERCENT','MONEY'}]
        edits=[]
        for rule,pattern,replacement in PHRASES:
            for match in re.finditer(pattern,text,re.I):
                if overlaps(match.start(),match.end(),blocked): continue
                if overlaps(match.start(),match.end(),[(e['start'],e['end']) for e in edits]): continue
                # Discourse adverbs must occur sentence-initially with comma.
                if rule.startswith(('contrast','consequence','addition')):
                    token=next((t for t in doc if t.idx==match.start()),None)
                    if token is None or token.i!=token.sent.start or text[match.end():match.end()+1]!=',': continue
                # Prevent an infinitival complement after rather-than substitution.
                if rule=='alternative' and re.match(r'\s+(?:to|of)\b',text[match.end():]): continue
                value=replacement
                if match[0].isupper(): value=value.upper()
                elif match[0][0].isupper(): value=value[0].upper()+value[1:]
                edits.append({'rule':'lexical.'+rule,'start':match.start(),'end':match.end(),'before':match[0],'after':value})
        for t in doc:
            if t.pos_!='VERB' or t.lemma_ not in VERBS or overlaps(t.idx,t.idx+len(t),blocked): continue
            if overlaps(t.idx,t.idx+len(t),[(e['start'],e['end']) for e in edits]): continue
            if t.lemma_ in {'begin','start','try','attempt','continue'}:
                complements=[c for c in t.children if c.dep_=='xcomp' and c.pos_=='VERB']
                if not complements or not any(c.text=='to' for comp in complements for c in comp.children): continue
                if t.lemma_=='continue': continue
            elif t.lemma_ in {'happen','occur'}:
                if any(c.dep_ in {'dobj','prt','xcomp','ccomp'} or c.text=='to' for c in t.children):continue
            elif t.lemma_ in {'allow','permit'}:
                if not any(c.dep_=='xcomp' for c in t.children):continue
            elif t.lemma_ in {'understand','comprehend'}:
                if any(c.dep_=='prt' for c in t.children):continue
            else:
                objects=[c for c in t.children if c.dep_=='dobj']
                if len(objects)!=1 or objects[0].pos_ not in {'NOUN','PROPN'}: continue
                if any(c.dep_=='prt' for c in t.children): continue
                if objects[0].lemma_ in {'time','favor','favour','influence','support','attention','silence','story','idea','argument'}: continue
                if t.lemma_=='obtain': continue
            from lemminflect import getInflection
            forms=getInflection(VERBS[t.lemma_],tag=t.tag_)
            if not forms: continue
            value=forms[0]
            if t.text[0].isupper():value=value[0].upper()+value[1:]
            edits.append({'rule':'lexical.verb_'+t.lemma_,'start':t.idx,'end':t.idx+len(t),'before':t.text,'after':value})
        for t in doc:
            if overlaps(t.idx,t.idx+len(t),blocked+[(e['start'],e['end']) for e in edits]):continue
            value=None
            adverbs={'often':'frequently','frequently':'often','perhaps':'maybe','maybe':'perhaps',
                     'especially':'particularly','particularly':'especially','mainly':'primarily',
                     'primarily':'mainly','probably':'in all probability','suddenly':'all of a sudden'}
            if t.pos_=='ADV' and t.lower_ in adverbs:
                value=adverbs[t.lower_]
            if t.lower_=='enough' and t.dep_ in {'amod','det'} and t.head.pos_=='NOUN' and t.i+1==t.head.i:
                value='sufficient'
            if t.lower_=='sufficient' and t.dep_=='amod' and t.head.pos_=='NOUN' and t.i+1==t.head.i:
                value='enough'
            if t.lower_ in {'many','numerous'} and t.dep_ in {'amod','det'} and t.head.tag_=='NNS' and t.i+1==t.head.i:
                # Exclude interrogatives and degree-comparative phrases.
                if t.i==0 or doc[t.i-1].lower_ not in {'how','so','as','too','that','this'}:
                    value={'many':'numerous','numerous':'many'}[t.lower_]
            if t.lower_ in {'large','big'} and t.dep_=='amod' and t.head.lemma_ in {'house','room','city','family','building','group','crowd','garden','village','company','school'}:
                value={'large':'big','big':'large'}[t.lower_]
            if value:
                if ' ' in value and (any(c.dep_=='advmod' for c in t.children) or (t.i and doc[t.i-1].lower_ in {'so','very','quite','rather','more','most','less','too','only'})):continue
                if t.text[0].isupper():value=value[0].upper()+value[1:]
                edits.append({'rule':'lexical.context_'+t.lower_,'start':t.idx,'end':t.idx+len(t),'before':t.text,'after':value})
        return apply(text,edits),edits

    def _voice(self,sent):
        root=sent.root
        if root.lemma_ not in VOICE or root.tag_ not in {'VBD','VBP','VBZ'}:return None
        children=list(root.children)
        if any(t.dep_ in {'aux','auxpass','neg','ccomp','xcomp','conj','advcl'} for t in children):return None
        subs=[t for t in children if t.dep_=='nsubj']; objs=[t for t in children if t.dep_=='dobj']
        if len(subs)!=1 or len(objs)!=1:return None
        subject,obj=subs[0],objs[0]
        if obj.lower_.endswith(('self','selves')):return None
        st,ot=sorted(subject.subtree,key=lambda t:t.i),sorted(obj.subtree,key=lambda t:t.i)
        if st[0].i!=sent.start or not (st[-1].i+1==root.i and root.i+1==ot[0].i):return None
        if sent[-1].text!='.':return None
        tail=sent.doc[ot[-1].i+1:sent.end-1]
        if any(t!=root and t.head==root and t.dep_ not in {'nsubj','dobj','prep','advmod','punct'} for t in sent):return None
        if any(t.dep_ in {'advcl','relcl','ccomp','conj','neg'} for t in tail):return None
        if any(t.lower_ in SCOPE for t in tail):return None
        if tail and not all(t.head==root or t.head.i>=tail.start for t in tail):return None
        allowed={'det','amod','compound','poss','case','nummod'}
        if any(t!=head and t.dep_ not in allowed for head,ts in ((subject,st),(obj,ot)) for t in ts):return None
        if any(t.lower_ in SCOPE for t in st+ot):return None
        if any(t.lower_ in {'a','an'} for t in st) and any(t.lower_ in {'a','an'} for t in ot):return None
        if any(t.dep_=='poss' for t in st+ot):return None
        a=sent.doc[st[0].i:st[-1].i+1].text; p=sent.doc[ot[0].i:ot[-1].i+1].text
        if subject.pos_=='PRON': a=PRONOUN_OBJECT.get(a.lower(),a)
        elif st[0].text in {'The','A','An'}:a=a[0].lower()+a[1:]
        if obj.pos_=='PRON':p=PRONOUN_SUBJECT.get(p.lower(),p)
        participle=root._.inflect('VBN')
        if not participle:return None
        plural='Plur' in obj.morph.get('Number') or p.lower() in {'we','they','you'}
        be=('were' if plural else 'was') if root.tag_=='VBD' else ('are' if plural else 'is')
        if p=='I':be='was' if root.tag_=='VBD' else 'am'
        target=f'{p[0].upper()+p[1:]} {be} {participle} by {a}'+(' '+tail.text if tail else '')+'.'
        parsed=self.nlp(target)
        if parsed[:].root.lemma_!=root.lemma_ or not any(t.dep_=='auxpass' for t in parsed):return None
        return 'syntactic.passive',target

    def _split(self,sent):
        root=sent.root
        if sent[-1].text!='.' or root.tag_ not in {'VBD','VBP','VBZ'}:return None
        if any(t.lower_ in SCOPE or t.dep_ in {'neg','aux','auxpass','mark','relcl','ccomp'} for t in sent):return None
        subjects=[t for t in root.children if t.dep_=='nsubj']
        conjunctions=[t for t in root.children if t.dep_=='conj' and t.pos_=='VERB']
        if len(subjects)!=1 or len(conjunctions)!=1:return None
        s=subjects[0]; c=conjunctions[0]; st=list(s.subtree)
        # A shared object cannot be dropped when separating coordinated verbs.
        if any(v.lemma_ in VOICE and not any(t.dep_=='dobj' for t in v.children) for v in (root,c)):return None
        if st[0].i!=sent.start or st[-1].i+1!=root.i:return None
        if st[0].lower_ not in {'the','he','she','they','we','i','you','it'} and s.pos_!='PROPN':return None
        if any(t.dep_ in {'nsubj','aux','neg','cc','conj'} for t in c.children):return None
        connectors=[t for t in root.children if t.dep_=='cc' and t.lower_=='and']
        if len(connectors)!=1:return None
        cc=connectors[0]
        if c.i!=cc.i+1 or c.tag_!=root.tag_:return None
        first=sent.doc[sent.start:cc.i].text.rstrip(' ,')
        second=sent.doc[c.i:sent.end].text
        subject=sent.doc[st[0].i:st[-1].i+1].text
        return 'syntactic.shared_subject_split',f'{first}. {subject} {second}'

    def _adjunct(self,sent):
        # Move a temporal/location prepositional adjunct intact; no clause
        # deletion, pronoun substitution, or event reordering.
        root=sent.root
        if re.match(r'(?i)^(in fact|in addition|in contrast|on the other hand|in other words)\b',sent.text):return None
        if sent[-1].text!='.' or root.pos_ not in {'VERB','AUX'}:return None
        preps=[t for t in root.children if t.dep_=='prep' and t.i==sent.start and t.lower_ in {'in','on','at','during','after','before'}]
        if len(preps)!=1:return None
        prep=preps[0]; ts=list(prep.subtree); end=ts[-1].i+1
        if end>=root.i or sent.doc[end].text!=',':return None
        if any(t.dep_ in {'advcl','relcl','ccomp','conj'} or t.pos_=='PRON' for t in ts):return None
        if end+1>=sent.end-1:return None
        main=sent.doc[end+1:sent.end-1].text
        phrase=sent.doc[prep.i:end].text
        # Sentence casing must not change a proper-name token.
        if sent.doc[end+1].text[0].islower() and sent.doc[end+1].pos_=='PROPN':return None
        moved=self._move_fronted(sent,end,phrase)
        return ('syntactic.adjunct_reposition',moved) if moved else None

    def _move_fronted(self,sent,end,phrase):
        main_tokens=sent.doc[end+1:sent.end-1]
        clause=phrase[0].lower()+phrase[1:]
        # At the end of a multi-clause sentence, a moved adjunct can attach to
        # the last event instead of the original main predicate. Keep it next
        # to that predicate as a parenthetical after its subject instead.
        if any(t.dep_ in {'advcl','ccomp','conj','relcl','xcomp'} for t in main_tokens):
            subjects=[c for c in sent.root.children if c.dep_=='nsubj']
            if len(subjects)!=1:return None
            subject=sorted(subjects[0].subtree,key=lambda t:t.i)
            if subject[0].i!=end+1 or subject[-1].i>=sent.root.i:return None
            cut=subject[-1].i+1
            first=sent.doc[end+1:cut].text
            rest=sent.doc[cut:sent.end-1].text
            if not rest or rest[0] in ',;:':return None
            return first[0].upper()+first[1:]+', '+clause+', '+rest+'.'
        main=main_tokens.text
        return main[0].upper()+main[1:]+', '+clause+'.'

    def syntactic(self,text,doc):
        edits=[]; blocked=quote_spans(text)
        for sent in doc.sents:
            if overlaps(sent.start_char,sent.end_char,blocked):continue
            if '\n' in sent.text or '\r' in sent.text:continue
            change=self._voice(sent) or self._split(sent) or self._adjunct(sent) or self._subordinate(sent) or self._nominal(sent)
            if change:
                rule,target=change
                target=re.sub(r'(?<!\.)\.\.(?!\.)$','.',target)
                if numeric_literals(sent.text)!=numeric_literals(target):continue
                edits.append({'rule':rule,'start':sent.start_char,'end':sent.end_char,'before':sent.text,'after':target})
        return apply(text,edits),edits

    def _subordinate(self,sent):
        if sent[-1].text!='.' or sent[0].lower_ not in {'if','when','although','though','because','before','after','unless','while'}:return None
        clauses=[t for t in sent.root.children if t.dep_=='advcl' and any(c.i==sent.start and c.dep_=='mark' for c in t.children)]
        if len(clauses)!=1:return None
        tokens=[t for t in clauses[0].subtree if t.text!=',']
        if [t.i for t in tokens]!=list(range(sent.start,tokens[-1].i+1)):return None
        end=tokens[-1].i+1
        if end>=sent.end-2 or sent.doc[end].text!=',':return None
        if any(t.lower_ in {'then','otherwise'} for t in sent.doc[end+1:sent.end]):return None
        # Do not move a pronoun before/after a newly introduced named referent.
        if any(t.pos_=='PRON' for t in tokens) and any(t.pos_=='PROPN' for t in sent.doc[end+1:sent.end]):return None
        main=sent.doc[end+1:sent.end-1].text
        clause=sent.doc[sent.start:end].text
        moved=self._move_fronted(sent,end,clause)
        return ('syntactic.subordinate_reposition',moved) if moved else None

    def _nominal(self,sent):
        nouns={'decide':'a decision','try':'an attempt','attempt':'an attempt','promise':'a promise'}
        root=sent.root
        if root.lemma_ not in nouns:return None
        if not any(c.dep_=='xcomp' and any(t.lower_=='to' for t in c.children) for c in root.children):return None
        if any(c.dep_ in {'dobj','prt'} for c in root.children):return None
        # "try hard to" -> "make an attempt hard to" is not grammatical.
        if any(c.dep_=='advmod' and c.i>root.i for c in root.children):return None
        from lemminflect import getInflection
        forms=getInflection('make',tag=root.tag_)
        if not forms:return None
        value=forms[0]+' '+nouns[root.lemma_]
        if root.text[0].isupper():value=value[0].upper()+value[1:]
        offset=root.idx-sent.start_char
        return 'syntactic.event_nominalization',sent.text[:offset]+value+sent.text[offset+len(root):]

    def generate(self,text):
        if '\ufffd' in text:return None,'source_encoding_error'
        doc=self.nlp(text)
        lexical,le=self.lexical(text,doc)
        syntactic,se=self.syntactic(text,doc)
        if len(le)<3 or len({e['rule'] for e in le})<2:return None,'insufficient_lexical_sites'
        if len(se)<2:return None,'insufficient_structural_sites'
        if any(numeric_literals(text)!=numeric_literals(t) for t in (lexical,syntactic)):return None,'literal_mismatch'
        if len({normalized(t) for t in (text,lexical,syntactic)})!=3:return None,'non_distinct'
        return {'lexical':lexical,'syntactic':syntactic,'edits':{'lexical':le,'syntactic':se}},None
