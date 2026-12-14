"""Unseen dialogue selection via visible context and operation metadata only."""
from pathlib import Path
import sys
import random
from collections import defaultdict
import json
from audit_blind import OUT,PRIOR,HERE,read
sys.path.insert(0,str(HERE.parent/'phase146'))
from split import available,key,read_local,read as docs
FRESH=OUT/'fresh'
OTHER=OUT/'other'
FINAL=OUT/'cross'


def earlier():
    past=PRIOR.parent/'phase146'
    return ((past,'cases'),(past/'first','fresh'),(PRIOR,'cases'))


def prefix(turns,h):
    assert h>=2 and h%2==0
    return '\n'.join(('Assistant: ' if u%2 else 'User: ')+a['utterance'] for u,a in enumerate(turns[:h-1]))[-1200:]


def build(folder=FRESH,width=24,seed=153000,extra=()):
    specs,pool=available()
    history=earlier()+tuple((d,'cases') for d in extra)
    seen={(i,j) for d,_ in history for b in read(d/'local_ids.json') for i,j,*_ in b}
    used={key(v) for d,k in history for b in read(d/'inputs.json')[k] for v in b}
    assert len(seen)==len(used)==829+sum((552,672)[:len(extra)])
    choices={}
    for k,group in sorted(pool.items()):
        candidates=[a for a in group if a[:2] not in seen and key(a[3]) not in used]
        if len(candidates)>=width:
            choices[k]=random.Random(seed+k).sample(candidates,width)
    learned={b[0]['spec'] for g in read_local(131,'inputs')['groups'] for b in g}
    assert not learned.intersection(choices)
    contexts=defaultdict(list)
    for group in choices.values():
        for i,j,h,v in group:
            contexts[i].append((j,h,v))
    for i,items in contexts.items():
        text=docs(f'dialogues_{i:03d}')
        for j,h,v in items:
            turns=text[j]['turns']
            assert v['turns'][0][1]==turns[h]['utterance'][:700]
            v['prefix']=prefix(turns,h)
    data=dict(cases=[[v for _,_,_,v in b] for b in choices.values()],exam={k:specs[k] for k in choices})
    source=[[[i,j,k,h] for i,j,h,v in g] for k,g in choices.items()]
    assert len({(i,j) for b in source for i,j,*_ in b})==len({key(v) for b in data['cases'] for v in b})==width*len(data['cases'])
    folder.mkdir(exist_ok=False)
    for name,x in [('inputs',data),('local_ids',source)]:
        (folder/f'{name}.json').write_text(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    print('operations',len(source),'dialogs',len(source)*width,'questions',
          sum(len(v['turns'])*len(specs[v['spec']]['fields']) for b in data['cases'] for v in b))


if __name__=='__main__':
    if sys.argv[1:]==['2']:
        build(OTHER,32,162000,(FRESH,))
    elif sys.argv[1:]==['3']:
        build(FINAL,32,166000,(FRESH,OTHER))
    else:
        assert len(sys.argv)==1
        build()
