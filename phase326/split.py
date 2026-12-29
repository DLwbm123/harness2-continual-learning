"""Keep new parent identities and every protected layout outside the decision-credit audit."""
from pathlib import Path
from collections import defaultdict
from random import Random
from common import save,load

COUNTS=(8,8,8,8,1,7)
def room(p):return int(p.split('/')[0].split('-')[-1])

def make(base,reserve,original,second,last,root):
    prior={p.split('/')[0] for c in base for k in ('fit','held','probe') for p in c[k]}
    prior.update(p.split('/')[0] for g in reserve for p in g)
    assert len(prior)==408
    for split,n in ((original,532),(second,572),({'x':last},594)):
        prior.update(p.split('/')[0] for groups in split.values() for g in groups for p in g)
        assert len(prior)==n
    protected={room(p) for k in ('V','W') for g in original[k] for p in g}
    t={room(p) for g in original['T'] for p in g}
    used={room(p) for g in last for p in g}
    files=defaultdict(list)
    for p in sorted(root.glob('*/*/game.tw-pddl')):
        name=p.parent.parent.name
        if name not in prior and room(name) not in protected:files[name].append(str(p.relative_to(root)))
    items=[]
    meta=[]
    rng=Random(32641)
    for j,c in enumerate(base):
        pool=[q for q in sorted(files) if q.split('-')[0]==c['family'] and (j==4 or room(q) not in t)]
        rng.shuffle(pool)
        pool.sort(key=lambda q:room(q) in used)
        first={}
        for q in pool:first.setdefault(room(q),q)
        assert len(first)>=COUNTS[j]
        take=list(first.values())[:COUNTS[j]]
        for q in take:items.append(dict(stage=j,source=rng.choice(files[q])))
        meta.append(dict(stage=j,available=len(pool),n=len(take),
                         shared_last=sum(room(q) in used for q in take),shared_t=sum(room(q) in t for q in take)))
    rng.shuffle(items)
    identities={x['source'].split('/')[0] for x in items}
    assert all((root/x['source']).is_file() for x in items)
    assert len(identities)==len(items)==40 and not prior&identities and not protected & set(map(room,identities))
    return items,dict(excluded=len(prior),parents=len(items),layouts=len(set(map(room,identities))),tasks=meta)

if __name__=='__main__':
    seq,meta=make(*[load(Path(k+'.json')) for k in ('cohort','reserve','original','second','last')],
                  Path('data/json_2.1.1/train'))
    for k,z in [('sets.json',seq),('split.info',meta)]:
        f=Path(k)
        if f.is_file():assert load(f)==z
        else:save(f,z)
    print(meta)
