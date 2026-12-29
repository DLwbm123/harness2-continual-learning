"""Use only metadata before assigning completely new problems and disjoint training and probe rooms."""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
from itertools import combinations
import json

FAMILIES=(0,1,2,3,5)
def room(name):return int(name.split('/')[0].split('-')[-1])

def allocate(cohort,reserve,old,second,last,extra,root):
    prior={p.split('/')[0] for group in cohort for k in ('fit','held','probe') for p in group[k]}
    prior.update(p.split('/')[0] for g in reserve for p in g)
    assert len(prior)==408
    for source,count in ((old,532),(second,572),({'r':last},594)):
        prior.update(p.split('/')[0] for groups in source.values() for g in groups for p in g)
        assert len(prior)==count
    prior.update(p['source'].split('/')[0] for p in extra)
    assert len(prior)==634
    avoid={room(p) for k in ('T','V','W') for group in old[k] for p in group}
    allowed={cohort[j]['family']:j for j in FAMILIES}
    files=defaultdict(list)
    for p in sorted(root.glob('*/*/game.tw-pddl')):
        name=p.parent.parent.name
        if name in prior or room(name) in avoid or name.split('-')[0] not in allowed:continue
        files[name].append(str(p.relative_to(root)))
    rng=Random(32741)
    pool={i:defaultdict(list) for i in FAMILIES}
    order=sorted(files)
    rng.shuffle(order)
    for name in order:pool[allowed[name.split('-')[0]]][room(name)].append(name)
    candidates=list(pool[1])
    rng.shuffle(candidates)
    def choices():
        for n in (6,5,4,7,8,9,10,11,12):
            if len(candidates)-n<4:continue
            for rooms in combinations(candidates,n):
                if sum(len(pool[1][k]) for k in rooms)>=12 and all(len(set(pool[j])-set(rooms))>=4 for j in FAMILIES):
                    yield rooms
    chosen=next(choices(),None)
    assert chosen,'insufficient independent layouts'
    selected=[pool[1][k][r] for r in range(12) for k in chosen if r<len(pool[1][k])][:12]
    def item(k,j):return dict(stage=j,source=rng.choice(files[k]))
    train=[item(k,1) for k in selected]
    probe=[]
    for j in FAMILIES:
        cells=sorted(set(pool[j])-set(chosen))
        rng.shuffle(cells)
        probe.extend(item(pool[j][cell][0],j) for cell in cells[:4])
    rng.shuffle(train)
    rng.shuffle(probe)
    parents={r['source'].split('/')[0] for r in train+probe}
    assert len(parents)==32 and not prior&parents and not avoid&{room(p) for p in parents}
    tr={room(p['source']) for p in train}
    pr={room(p['source']) for p in probe}
    assert 4<=len(tr)<=12 and not tr&pr and len(train)==12
    assert Counter(r['stage'] for r in probe)==Counter({j:4 for j in FAMILIES})
    assert all((root/p['source']).is_file() for p in train+probe)
    return train,probe,dict(excluded=634,train_rooms=len(tr),probe_rooms=len(pr),
                            pool={k:sum(map(len,v.values())) for k,v in pool.items()})

if __name__=='__main__':
    train,probe,meta=allocate(*[json.loads(Path(k+'.json').read_text()) for k in
         ('cohort','reserve','original','second','last','extra')],Path('data/json_2.1.1/train'))
    for name,value in (('train.json',train),('probe.json',probe),('split.info',meta)):
        p=Path(name)
        if p.exists():assert json.loads(p.read_text())==value
        else:
            with p.open('x') as f:json.dump(value,f)
    print(meta)
