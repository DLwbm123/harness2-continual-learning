"""Hold out fresh parent directories within the original development pool only."""
from pathlib import Path
from collections import defaultdict
import random,json

def make(origin):
    root=Path('data/json_2.1.1/train')
    used={p.split('/')[0] for d in origin for k in ('fit','probe','held') for p in d[k]}
    assert len(used)==264
    new=defaultdict(lambda:defaultdict(list))
    for p in sorted(root.glob('*/*/game.tw-pddl')):
        task=p.parent.parent.name
        if task in used:continue
        new[task.split('-')[0]][task].append(str(p.relative_to(root)))
    rng=random.Random(31257)
    rows=[]
    for d in origin:
        candidates=list(new[d['family']].values())
        assert len(candidates)>=24
        rng.shuffle(candidates)
        rows.append([rng.choice(x) for x in candidates[:24]])
    parents={x.split('/')[0] for f in rows for x in f}
    assert len(parents)==144 and not (used & parents)
    return rows
if __name__=='__main__':
    rows=make(json.loads(Path('cohort.json').read_text()))
    p=Path('reserve.json')
    if p.exists():assert json.loads(p.read_text())==rows
    else:
        with p.open('x') as f:json.dump(rows,f,indent=1)
    print('six families x 24 fresh task directories, 264 prior task directories excluded')
