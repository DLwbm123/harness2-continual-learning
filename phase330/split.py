"""Fresh parents and rooms, using only episode identifiers."""
from pathlib import Path
import json,random
p=Path('..')
b=p/'trial328'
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
sp=json.load(open(b/'split.json'))
protected={room(x) for k in ('test','theta','cards') for g in sp[k] for x in g}
past={room(x) for g in sp['train'] for x in g}
prior.update(x.split('/')[0] for groups in sp.values() for g in groups for x in g)
assert len(prior)==716
pool={j:{r:{n:w for n,w in v.items() if n not in prior} for r,v in opts.items() if r not in protected and set(v)-prior} for j,opts in pool.items()}

rng=random.Random(33041)
used=set(past)
def take(j,n):
    options=sorted(set(pool[j])-used)
    rooms=rng.sample(options,n)
    used.update(rooms)
    return [rng.choice(sorted(pool[j][r].values())) for r in rooms]
clean=take(1,4)
place=take(0,4)
dual=take(5,12)
train=[[],[],[],[],dual[:4]]
test=[place,clean,[],[],dual[4:]]
all_files=place+clean+dual
assert len({room(v) for v in all_files})==20
assert all(room(v) not in avoid|protected|past and v.split('/')[0] not in prior for v in all_files)
s=dict(train=train,test=test)
out=Path('split.json')
if out.exists():assert json.loads(out.read_text())==s
else:out.write_text(json.dumps(s))
print('excluded',len(prior),'fresh rooms',len(all_files))
