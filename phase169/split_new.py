"""Reserve a new cohort by visible first-service context and metadata only."""
from pathlib import Path
import sys
import json
import random
from collections import defaultdict

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OUT=BASE/'runs'/HERE.name
sys.path.insert(0,str(BASE/'phase153'))
from fresh import FRESH, OTHER, FINAL, earlier, available, docs, prefix, key, read, read_local


def build(name,width,seed,older=()):
    target=OUT/name
    assert not target.exists()
    specs,pool=available()
    history=earlier()+tuple((x,'cases') for x in (FRESH,OTHER,FINAL,*[OUT/n for n in older]))
    seen={(i,j) for d,_ in history for b in read(d/'local_ids.json') for i,j,*_ in b}
    texts={key(v) for d,k in history for b in read(d/'inputs.json')[k] for v in b}
    assert len(seen)==len(texts)>=2693
    choices={}
    for k,group in sorted(pool.items()):
        candidates=[a for a in group if a[:2] not in seen and key(a[3]) not in texts]
        if len(candidates)>=width:
            choices[k]=random.Random(seed+k).sample(candidates,width)
    learned={b[0]['spec'] for g in read_local(131,'inputs')['groups'] for b in g}
    assert learned.isdisjoint(choices) and len(choices)>=10
    requests=defaultdict(list)
    for group in choices.values():
        for i,j,h,v in group:
            requests[i].append((j,h,v))
    for i,rows in requests.items():
        dialogs=docs(f'dialogues_{i:03d}')
        for j,h,v in rows:
            turns=dialogs[j]['turns']
            assert v['turns'][0][1]==turns[h]['utterance'][:700]
            v['prefix']=prefix(turns,h)
    data=dict(cases=[[v for _,_,_,v in b] for b in choices.values()],exam={k:specs[k] for k in choices})
    source=[[[i,j,k,h] for i,j,h,v in g] for k,g in choices.items()]
    assert len({(i,j) for b in source for i,j,*_ in b})==len({key(v) for b in data['cases'] for v in b})==width*len(data['cases'])
    target.mkdir()
    for n,x in (('inputs',data),('local_ids',source)):
        (target/f'{n}.json').write_text(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    print(name, 'excluded',len(seen),'ops',len(source),'dialogs',len(source)*width,'positions',
          sum(len(v['turns'])*len(specs[v['spec']]['fields']) for b in data['cases'] for v in b))


if __name__=='__main__':
    build('pilot',16,169000)
