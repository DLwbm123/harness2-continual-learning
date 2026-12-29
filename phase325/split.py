"""Only train parent metadata. Separate old problems, both protected evaluation layouts and all six tasks."""
from pathlib import Path
from random import Random
from collections import defaultdict
import json
from common import load,save

def room(p):return int(p.split('/')[0].split('-')[-1])

def make(cohort,reserve,original,previous,root):
    avoid={p.split('/')[0] for c in cohort for role in ('fit','probe','held') for p in c[role]}
    avoid.update(p.split('/')[0] for g in reserve for p in g)
    assert len(avoid)==408
    for manifest,n in [(original,532),(previous,572)]:
        avoid.update(p.split('/')[0] for rows in manifest.values() for g in rows for p in g)
        assert len(avoid)==n
    protect={room(x) for k in ('W','V') for row in original[k] for x in row}
    training={room(x) for row in original['T'] for x in row}
    assert not training & protect
    groups=defaultdict(list)
    for item in sorted(root.glob('*/*/game.tw-pddl')):
        name=item.parent.parent.name
        if name not in avoid and room(name) not in protect:
            groups[name].append(str(item.relative_to(root)))
    rng=Random(32541)
    result=[]
    counts=[]
    for j,c in enumerate(cohort):
        n=2 if j==4 else 4
        pool=[k for k in sorted(groups) if k.split('-')[0]==c['family'] and (j==4 or room(k) not in training)]
        assert len(pool)>=n
        counts.append(len(pool))
        rng.shuffle(pool)
        first={}
        for k in pool:first.setdefault(room(k),k)
        seq=list(first.values())+[k for k in pool if first[room(k)]!=k]
        out=[rng.choice(groups[k]) for k in seq[:n]]
        assert len(set(map(room,out)))==min(len(first),n)
        result.append(out)
    parents={x.split('/')[0] for row in result for x in row}
    assert len(parents)==22 and not parents&avoid and not set(map(room,parents))&protect
    assert all((root/x).is_file() for row in result for x in row)
    return result,dict(pool=counts,excluded=len(avoid),parents=len(parents),layouts=len(set(map(room,parents))),
                       per_task=[len(set(map(room,g))) for g in result],
                       shared_train=[sum(room(p) in training for p in g) for g in result])

if __name__=='__main__':
    assert load(Path('eligible.json'))==dict(complete=True,pass_local=False,pass_all=False)
    args=[load(Path(name+'.json')) for name in ('cohort','reserve','original','previous')]
    seq,meta=make(*args,Path('data/json_2.1.1/train'))
    for key,v in [('sets.json',seq),('split.info',meta)]:
        path=Path(key)
        if path.exists():assert load(path)==v
        else:save(path,v)
    print(meta)
