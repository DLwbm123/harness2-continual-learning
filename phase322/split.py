"""Problem-directory split. Draw by metadata only and keep layouts disjoint across roles."""
from collections import defaultdict
from pathlib import Path
from random import Random
import json

def make(cohort, reserve, root):
    prior={f.split('/')[0] for c in cohort for k in ('fit','held','probe') for f in c[k]}
    blocked={f.split('/')[0] for group in reserve for f in group}
    assert len(prior)==264 and len(blocked)==144 and not prior & blocked
    excluded=prior|blocked
    files=defaultdict(list)
    for p in sorted(root.glob('*/*/game.tw-pddl')):
        if p.parent.parent.name not in excluded:
            files[p.parent.parent.name].append(str(p.relative_to(root)))
    family=[c['family'] for c in cohort]
    assert len(family)==6
    pools=[[g for g in sorted(files) if g.split('-')[0]==k] for k in family]
    room=lambda g: int(g.split('-')[-1])
    # Balance roles globally by layout. T is independent of V/W and A is independent of B.
    # Hold the evaluation, transfer, and new training sets apart whenever feasible.
    counts=dict(W=8,V=4,B=4,T=2,A=4)
    rng=Random(32241)
    layouts=sorted(set(map(room,files)))
    for trial in range(20000):
        order=layouts.copy()
        rng.shuffle(order)
        n=len(order)
        a,b,c,d=(int(x*n) for x in (.32,.49,.68,.80))
        partitions=dict(W=order[:a],V=order[a:b],B=order[b:c],T=order[c:d],A=order[d:])
        clean={s:[[k for k in pool if room(k) in rooms] for pool in pools]
               for s,rooms in partitions.items()}
        if all(len(q)>=counts[s] for s,qs in clean.items() for j,q in enumerate(qs) if s!='B' or j>=2):
            break
    else: raise ValueError('insufficient layout separation')
    result={}
    for s,qs in clean.items():
        result[s]=[]
        for j,candidates in enumerate(qs):
            if s=='B' and j<2:
                result[s].append([])
                continue
            rng.shuffle(candidates)
            keys=candidates
            unique={}
            for k in keys:unique.setdefault(room(k),k)
            head=list(unique.values())
            seq=head+[k for k in keys if k not in head]
            result[s].append([rng.choice(files[k]) for k in seq[:counts[s]]])
    ids=[x.split('/')[0] for qs in result.values() for q in qs for x in q]
    assert len(set(ids))==len(ids)==124 and not set(ids)&excluded
    assert all((root/x).is_file() for qs in result.values() for q in qs for x in q)
    use={k:{room(x.split('/')[0]) for q in qs for x in q} for k,qs in result.items()}
    assert all(not use[a]&use[b] for a in use for b in use if a!=b)
    meta=dict(excluded=len(excluded),remaining=list(map(len,pools)),draw=trial+1,
              counts={k:sum(map(len,v)) for k,v in result.items()},
              layouts={k:len(v) for k,v in use.items()})
    return result,meta

if __name__=='__main__':
    read=lambda p:json.loads(Path(p).read_text())
    split,meta=make(read('cohort.json'),read('reserve.json'),Path('data/json_2.1.1/train'))
    print(meta)
    for p,z in [('sets.json',split),('split.info',meta)]:
        if Path(p).exists():assert read(p)==z
        else: Path(p).write_text(json.dumps(z))
