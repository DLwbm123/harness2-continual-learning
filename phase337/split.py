"""Disjoint by parent and room. No environment payload is read here."""
from io328 import *
import random
ns={}
text=Path('../trial330/split.py').read_text().split('rng=random.Random(33041)')[0]
assert 'assert len(prior)==716' in text and 'def take(' not in text
exec(compile(text,'<prior>','exec'),ns)
room=ns['room']
old=read('../trial330/split.json')
mid=read('../trial331/parts.json')
extra={x for a in old.values() for g in a for x in g}|{x for g in mid.values() for x in g}
prior=ns['prior'] | {x.split('/')[0] for x in extra}
assert len(prior)==750
used=ns['past']|ns['avoid']|ns['protected']|set(map(room,extra))
pool=ns['pool']
rng=random.Random(33741)
def draw(f,n):
    avail={r:sorted(w for name,w in parents.items() if name not in prior)
           for r,parents in pool[f].items() if r not in used and set(parents)-prior}
    picks=rng.sample(sorted(avail),n)
    used.update(picks)
    return [rng.choice(avail[r]) for r in picks]
e=draw(5,12)
a=draw(0,8)
assert len(set(map(room,a+e)))==20
assert all(x.split('/')[0] not in prior for x in a+e)
train=ns['sp']['train'][:4]+[mid['train']]
assert [len(x) for x in train]==[4,4,4,4,9]
sp=dict(train=train,test=[a,[],[],[],e])
if Path('split.json').exists():assert read('split.json')==sp
else:save('split.json',sp)
print('excluded',len(prior),'fresh',len(a+e))
