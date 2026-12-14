"""Form a neutral transfer split, blind to state values. Raw documents stay local."""
import json
from collections import defaultdict
import random
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'runs'/'phase150'
sys.path.insert(0,str(ROOT/'phase146'))
from split import available,read,read_local,key,OUT


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')


def main():
    HERE.mkdir(parents=True,exist_ok=True)
    if not (HERE/'start').exists():
        (HERE/'start').write_text(str(time.time()))
    def previous(d,n):
        return json.loads((d/(n+'.json')).read_text())
    specs,pool=available()
    blocked={(i,j) for p in (OUT,OUT/'first') for b in previous(p,'local_ids') for i,j,*_ in b}
    skip={key(v) for p,typ in ((OUT,'cases'),(OUT/'first','fresh')) for b in previous(p,'inputs')[typ] for v in b}
    tasks=[]; ids=[]; contexts=defaultdict(list)
    for s,buf in sorted(pool.items()):
        choices=[(i,j,h,v) for i,j,h,v in buf if (i,j) not in blocked and key(v) not in skip]
        if len(choices)<16:
            continue
        picks=random.Random(150000+s).sample(choices,16)
        for i,j,h,v in picks:
            contexts[i].append((j,h,v))
        ids.append([[i,j,s,h] for i,j,h,v in picks])
        tasks.append([v for i,j,h,v in picks])
    learned={t[0]['spec'] for g in read_local(131,'inputs')['groups'] for t in g}
    used={v['spec'] for b in tasks for v in b}
    assert len(used)==len(tasks)==27 and learned.isdisjoint(used)
    assert len(set((i,j) for b in ids for i,j,*_ in b))==len({key(v) for b in tasks for v in b})==432
    for i,b in contexts.items():
        docs=read(f'dialogues_{i:03d}')
        for j,h,v in b:
            turns=docs[j]['turns']
            assert h>=2 and h%2==0 and turns[h]['utterance'][:700]==v['turns'][0][1]
            v['prefix']='\n'.join(('Assistant: ' if u%2 else 'User: ')+a['utterance']
                                  for u,a in enumerate(turns[:h-1]))[-1200:]
    dump(HERE/'local_ids.json',ids)
    dump(HERE/'inputs.json',dict(exam={k:specs[k] for k in used},cases=tasks))
    print(len(tasks),sum(len(v['turns'])*len(specs[v['spec']]['fields']) for b in tasks for v in b),
          (HERE/'inputs.json').stat().st_size)

if __name__=='__main__':
    main()
