"""Build sealed training, development and blind inputs from the published JSONL splits."""
from pathlib import Path
import json,re,sys
tasks=('bioasq','gad','pubmed_rct','scifact','druglib','litcovid','ddi','pubmedqa','pubhealth','chemprot')
labels=(
    ('yes','no'),('A','B'),('background','objective','methods','results','conclusions'),
    ('SUPPORT','CONTRADICT','NOINFO'),('positive','negative','neutral'),
    ('prevention','treatment','mechanism','diagnosis','transmission','epidemic forecasting','case report'),
    ('ddi-false','ddi-mechanism','ddi-effect','ddi-advise','ddi-int'),
    ('yes','no','maybe'),('true','false','mixture','unproven'),('CPR:3','CPR:4','CPR:5','CPR:6','CPR:9','false')
)
questions=(
    'Answer the biomedical question using the context.',
    'Classify the gene–disease relation using the specified A/B convention.',
    'Classify the role of the sentence in a randomized trial abstract.',
    'Assess the scientific claim using the evidence.',
    'Classify the sentiment of the drug review.',
    'Classify the topic of the article.',
    'Classify the interaction between the two marked drugs.',
    'Answer the research question given the study.',
    'Assess the public health claim using the evidence.',
    'Classify the marked chemical–gene relation. CPR:3 denotes upregulation, CPR:4 downregulation, CPR:5 agonist, CPR:6 antagonist and CPR:9 substrate or product.'
)
words=re.compile(r'\b(true|false|mixture|unproven)\b',re.I)
def clean(i,s):
    if i==8:
        a,sep,b=s.partition('Evidence:')
        s=(a+sep+words.sub('[MASK]',b)) if sep else words.sub('[MASK]',s)
    return s.strip()
def choices(i):
    return ('yes','no') if i==5 else ('has_relation','no_relation') if i==1 else labels[i]
def targets(i,g):
    if i==5:
        terms={x.strip().lower() for x in g.split(';') if x.strip()}
        assert terms and terms<=set(labels[i]),terms-set(labels[i])
        return [int(k not in terms) for k in labels[i]]
    return [[x.lower() for x in labels[i]].index(g.strip().lower())]
def write(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
def prepare(root):
    src=root/'upstream/data'
    audit={}
    for split in ('train','dev','test'):
        export=[]
        for i,name in enumerate(tasks):
            f=src/name/f'{name}_{split}.jsonl'
            rows=[json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            d={'texts':[clean(i,r['sentence']) for r in rows]}
            if split!='test':
                d['y']=[targets(i,r['gold']) for r in rows]
                if i==8:
                    matched=0
                    for r in rows:
                        a=words.findall(r['sentence'].partition('Evidence:')[2])
                        matched+=int(bool(a) and a[-1].lower()==r['gold'].lower())
                    audit[split+'_last_word']=matched
            audit[split+'_'+name]=len(rows)
            export.append(d)
        write(root/(split+'.json'),export)
    write(root/'audit.json',audit)
    print(audit)
if __name__=='__main__':prepare(Path(sys.argv[1]))
