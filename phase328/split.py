"""Assign solely from file metadata prior to any rollouts."""
import json,random
from pathlib import Path
p=Path('..')
f=p/'trial327'
def get(key):return json.loads((f/(key+'.json')).read_text())
c=get('cohort')
prior={v.split('/')[0] for group in c for k in ('fit','held','probe') for v in group[k]}
prior.update(v.split('/')[0] for g in get('reserve') for v in g)
for s in (get('original'),get('second'),{'r':get('last')}):
 prior.update(v.split('/')[0] for groups in s.values() for g in groups for v in g)
prior.update(row['source'].split('/')[0] for k in ('extra','train','probe') for row in get(k))
room=lambda name:int(name.split('/')[0].split('-')[-1])
avoid={room(v) for k in ('T','V','W') for group in get('original')[k] for v in group}
assert len(prior)==666
ft={c[i]['family']:i for i in (0,1,2,3,5)}
pool={i:{} for i in ft.values()}
root=f/'data/json_2.1.1/train'
for path in sorted(root.glob('*/*/game.tw-pddl')):
 name=path.parent.parent.name
 j=ft.get(name.split('-')[0])
 if j is None or name in prior or room(name) in avoid:continue
 pool[j].setdefault(room(name),{}).setdefault(name,str(path.relative_to(root)))

r=random.Random(32841)
layout={}
sets={'train':[4,4,4,4,0],'theta':[4,4,2,0,0],'cards':[1,2,1,0,0],'test':[4]*5}
for attempt in range(4096):
 assigned={}
 ids={k:[[] for _ in vals] for k,vals in sets.items()}
 def draw():
    for unit in (2,3,1,0,4):
        family=(0,1,2,3,5)[unit]
        options=pool[family]
        labels=list(sets)
        r.shuffle(labels)
        for label in labels:
            size=sets[label][unit]
            rooms=sorted(options);r.shuffle(rooms)
            choices=[q for q in rooms if assigned.get(q)==label]+[q for q in rooms if q not in assigned]
            if len(choices)<size:return False
            for q in choices[:size]:
                assigned[q]=label
                x=r.choice(sorted(options[q].values()))
                ids[label][unit].append(x)
    return True
 if draw():break
else:raise RuntimeError('infeasible')
files=[w for v in ids.values() for l in v for w in l]
assert len(set(x.split('/')[0] for x in files))==len(files)==50
assert all(room(w) not in avoid and w.split('/')[0] not in prior for w in files)
assert all(assigned[room(x)]==k for k,v in ids.items() for group in v for x in group)
for key,vals in sets.items():
    assert [len(set(map(room,g))) for g in ids[key]]==vals
out=Path('split.json')
if out.exists():assert json.loads(out.read_text())==ids
else:out.write_text(json.dumps(ids))
print('metadata check',len(prior),len(files),{k:list(map(len,v)) for k,v in ids.items()},{k:list(assigned.values()).count(k) for k in sets})
