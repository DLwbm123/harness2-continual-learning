"""Post hoc scene sensitivity. The predeclared acceptance result is computed separately."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
from random import Random
import json
from compare import scene

def analyze(data):
    samples=[scene(g,[0,1]) for g in data['groups'] if g['role']=='B' and g['n']]
    assert len(samples)==16
    fam=defaultdict(list)
    rooms=defaultdict(list)
    for i,row in enumerate(samples):
        fam[row['family']].append(i)
        rooms[row['layout']].append(i)
    assert len(fam)==4 and all(len(v)==4 for v in fam.values())
    out={}
    for tag in ('PK-PS','PK-U','PK-K','PK-random','PK-OL'):
        obs=[r['score'][tag] for r in samples]
        def estimate(index):return mean(obs[i] for i in index)
        def conditional(fresh):
            groups=[[i for i in block if samples[i]['fresh']==fresh] for block in fam.values()]
            values=[estimate(g) if g else None for g in groups]
            return dict(counts=list(map(len,groups)),stratum=values,
                        overall=estimate([i for g in groups for i in g]),
                        equal_family=mean(values) if all(groups) else None)
        def bounds(stratified):
            rng=Random(32266 if stratified else 32267)
            scores=[]
            blocks=list(rooms.values())
            for _ in range(10000):
                if stratified:ids=[rng.choice(g) for g in fam.values() for i in g]
                else:ids=[k for g in blocks for k in rng.choice(blocks)]
                scores.append(sum(obs[i] for i in ids)/len(ids))
            scores.sort()
            return scores[249],scores[9749]
        out[tag]=dict(fresh=conditional(True),old_layout=conditional(False),
                      family_interval=bounds(True),layout_interval=bounds(False))
    return out

if __name__=='__main__':
    root=Path(__file__).resolve().parent/'recorded'
    analysis=analyze(json.loads((root/'summary.json').read_text()))
    (root/'sensitivity.json').write_text(json.dumps(analysis,allow_nan=False,indent=2)+'\n')
    print(analysis['PK-PS'],analysis['PK-U'])
