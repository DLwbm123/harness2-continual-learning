"""No simulator or torch dependency. Inputs are only previous public training traces."""
from io328 import *
from collections import Counter
import re

old=Path('../trial331/output')
def form():
    episodes=read('../trial328/output/x0.json')
    forms={re.sub(r'^(put a )\w+( in )\w+\.$',r'\1{}\2{}.',x['goal']) for x in episodes}
    assert len(forms)==1 and next(iter(forms)).count('{}')==2
    return forms.pop()

def layout(part,q):
    return read('parts.json')[part][q].split('/')[0].split('-')[-1]

def held(part):
    assert part=='train' or (part=='dev' and Path('sealed').is_file())
    ids=read('parts.json')[part]
    rows={}
    def add(q,steps,obj=None):
        for i,z in enumerate(steps):
            if not z['valid']:return
            m=re.fullmatch(r'take (\w+ \d+) from (\w+ \d+)',z['act'])
            if not m:continue
            if obj is not None and m[1].split()[0]!=obj:continue
            assert z['obs'].startswith('You pick up the '+m[1]+' from ') and z['after']
            prefix=steps[:i+1]
            key=(q,tuple(y['act'] for y in prefix))
            row=dict(q=q,prefix=prefix,id=ids[q],item=m[1])
            if key in rows:assert rows[key]==row
            rows[key]=row
            break
    if part=='train':
        src=read(old/'choices.json')
        for path in sorted(old.glob('pair*.json')):
            for pack in read(path):
                d=src[pack['stats']['idx']]
                for suffix in pack['suffixes']:
                    add(d['q'],d['prefix']+suffix,d['goal'].split()[2])
    else:
        for row in read(old/'reviewr3.json'):
            if row['level'][0]:add(row['q'],row['steps'])
    result=[]
    for i,k in enumerate(sorted(rows)):
        for rep in (0,1):result.append(dict(rows[k],idx=i,rep=rep))
    return result

def paired(trials,arm,control):
    a,b=trials[arm],trials[control]
    assert len(a)==len(b) and all((x['idx'],x['rep'],x['q'])==(y['idx'],y['rep'],y['q'])
                              for x,y in zip(a,b,strict=True))
    ds=Counter()
    wins=losses=0
    for x,y in zip(a,b,strict=True):
        diff=int(x['ok'])-int(y['ok'])
        ds[x['q']]+=diff
        wins+=diff>0
        losses+=diff<0
    return dict(win=wins,loss=losses,net=wins-losses,parents=sum((d>0)-(d<0) for d in ds.values()))

def aggregate(trials):
    return {k:dict(n=len(v),delivered=sum(x['ok'] for x in v),invalid=sum(x['invalid'] for x in v),
                   direct=sum(x['direct'] for x in v)) for k,v in trials.items()}

def select(data):
    good=[r for r in data['G'] if r['ok'] and r['usable']]
    counts=Counter(x['q'] for x in good)
    rooms={layout('train',q) for q in counts}
    diff=paired(data,'G','N')
    yes=diff['net']>=4 and diff['parents']>=2 and len(counts)>=4 and len(rooms)>=3
    return dict(summary=aggregate(data),paired=diff,good=len(good),questions=len(counts),
                layouts=len(rooms),advance=yes),good,counts

def check(data):
    results={k:paired(data,'C',k) for k in ('N','F')}
    return dict(summary=aggregate(data),paired=results,
                advance=all(x['net']>=2 and x['parents']>=2 for x in results.values()))
