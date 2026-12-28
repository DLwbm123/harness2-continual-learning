"""Draw fresh train parents only. No score-dependent selection. Keep T,V,W completely apart."""
from pathlib import Path
from collections import defaultdict
from random import Random
import json

def create(cohort,reserve,old,root):
    order=[m['family'] for m in cohort]
    prior={x.split('/')[0] for c in cohort for k in ('fit','held','probe') for x in c[k]}
    prior.update(x.split('/')[0] for seq in reserve for x in seq)
    assert len(prior)==408
    for seqs in old.values():
        prior.update(x.split('/')[0] for seq in seqs for x in seq)
    assert len(prior)==532
    room=lambda x:int(x.split('/')[0].split('-')[-1])
    layouts=lambda roles:{room(x) for k in roles for seq in old[k] for x in seq}
    protected=layouts('TVW')
    old_ab=layouts('AB')
    pool=defaultdict(list)
    for p in sorted(root.glob('*/*/game.tw-pddl')):
        k=p.parent.parent.name
        if k not in prior and room(k) not in protected:
            pool[k].append(str(p.relative_to(root)))
    groups=[[p for p in sorted(pool) if p.split('-')[0]==f] for f in order]
    rng=Random(32261)
    candidates=sorted({room(p) for p in pool})
    for attempt in range(5000):
        rooms=candidates.copy()
        rng.shuffle(rooms)
        audit=set(rooms[:len(rooms)//2])
        eligible={k:[[p for p in g if (room(p) in audit)==(k=='B')] for g in groups] for k in 'AB'}
        if all(len(g)>=4 for k in 'AB' for j,g in enumerate(eligible[k]) if k=='A' or j>=2):
            break
    else:raise RuntimeError('insufficient separate layouts')
    result={}
    for k in 'BA':
        seqs=[]
        for j,g in enumerate(eligible[k]):
            if k=='B' and j<2:
                seqs.append([])
                continue
            rng.shuffle(g)
            if k=='B':g.sort(key=lambda p:room(p) in old_ab)
            best={}
            for p in g:best.setdefault(room(p),p)
            a=list(best.values())
            a.extend([p for p in g if p not in a])
            seqs.append([rng.choice(pool[p]) for p in a[:4]])
        result[k]=seqs
    ids={x.split('/')[0] for seqs in result.values() for seq in seqs for x in seq}
    areas={k:{room(x) for seq in result[k] for x in seq} for k in 'AB'}
    assert len(ids)==40 and not ids&prior and not areas['A']&areas['B']
    assert not (areas['A']|areas['B'])&protected
    fresh=sum(room(x) not in old_ab for seq in result['B'] for x in seq)
    meta=dict(excluded=len(prior),pool=list(map(len,groups)),draw=attempt+1,
              layouts={k:len(areas[k]) for k in 'AB'},overlap_old={k:len(areas[k]&old_ab) for k in 'AB'},
              never_audited_or_trained_in_322=fresh)
    return result,meta

if __name__=='__main__':
    read=lambda p:json.loads(Path(p).read_text())
    sets,meta=create(read('cohort.json'),read('reserve.json'),read('original.json'),Path('data/json_2.1.1/train'))
    for p,z in [('sets.json',sets),('split.info',meta)]:
        if Path(p).exists():assert read(p)==z
        else:Path(p).write_text(json.dumps(z))
    print(meta)
