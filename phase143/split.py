"""Prepare previously unused SGD turns and training schemas. No reference states."""
import sys
import time
import json
from pathlib import Path
from collections import defaultdict

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'runs'/'phase143'
sys.path.insert(0,str(BASE/'phase140'))
from select_rows import key,read,schema,visible,load


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'start').exists():
        (OUT/'start').write_text(str(time.time()))
    d=load(71)
    used={key(v) for b in d['batches'] for v in b['cases']}|{key(v) for v in d['dev']}
    for phase in (114,120,123,125,128,131):
        used.update(key(v) for g in load(phase)['groups'] for b in g for v in b)
    a=load(134)
    used.update(key(v) for g in a['fresh'] for b in g for v in b)
    for phase in (137,140):
        used.update(key(v) for b in load(phase)['fresh'] for v in b)
    tasks=[[b[0]['spec'] for b in g] for g in a['archives']]
    learned={i for g in tasks for i in g}
    specs,lookup=schema(read("schema"))
    assert specs==a['specs']
    pool=defaultdict(list)
    for i in range(1,128):
        for j,row in enumerate(read(f"dialogues_{i:03d}")):
            v=visible(row,specs,lookup)
            if v is None or v['spec'] in learned or key(v) in used:
                continue
            used.add(key(v))
            pool[v['spec']].append((i,j,v))
    ids=sorted(pool,key=lambda k:(-len(pool[k]),k))
    print([(k,len(pool[k])) for k in ids])
    assert [len(pool[k]) for k in ids]==[5,4,4,4,4,3,3,2,2,1,1,1]
    locs=[[[i,j,k,len(v['turns'])] for i,j,v in pool[k]] for k in ids]
    fresh=[[v for i,j,v in pool[k]] for k in ids]
    for name,data in [('inputs',dict(specs=specs,fresh=fresh)),('local_ids',locs),
            ('blind',dict(tasks=tasks,train={k:specs[k] for k in learned},
                          exam={k:specs[k] for k in ids},fresh=fresh))]:
        (OUT/(name+'.json')).write_text(json.dumps(data,separators=(',',':'))+'\n')


if __name__=='__main__':
    prepare()
