"""Only earlier train rooms. No previously held or fresh room is admitted."""
import json
import os
import shutil
from pathlib import Path
from io328 import save,read,out

s=Path('../trial328')
z=Path('../trial330')
for u in (s,z,Path('../trial329')):
    assert (u/'guard.exit').read_text().strip()=='0'
for name in ('home','tmp','output','cache'):
    Path(name).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3'):
    dest=Path(name)
    if not dest.exists():dest.symlink_to(os.path.relpath(s/name,dest.parent))
    assert dest.samefile(s/name)
for name in ('core.py','world.py','cards.py','template.py','devices.py','setup.sh','learn.py','distill.py','guard.py'):
    if not Path(name).exists():shutil.copyfile(z/name,name)
shutil.copyfile(s/'sample.py','engine.py')
shutil.copyfile(z/'options.py','options.py')
shutil.copyfile(z/'output/anchors.json',out('anchors'))
# Reuse the exact protected-room and parent exclusions, stopping before any draw.
part=(z/'split.py').read_text().split('rng=random.Random(33041)')[0]
assert 'assert len(prior)==716' in part and 'def take(' not in part
ns={}
exec(compile(part,'<partition>','exec'),ns)
r=ns['room']
orig=read(z/'split.json')
prior=ns['prior'] | {x.split('/')[0] for vv in orig.values() for v in vv for x in v}
assert len(prior)==736
def other(rooms):
    return sorted(x for room in rooms for n,x in ns['pool'][5].get(room,{}).items() if n not in prior)
old=orig['train'][4]
train=sorted(old+other(set(map(r,old))))
dev=other(ns['past'])
assert len(train)==len(dev)==9 and len(set(map(r,train)))==len(set(map(r,dev)))==4
assert len({x.split('/')[0] for x in train+dev})==18
assert set(map(r,train)).isdisjoint(set(map(r,dev)))
blocked=ns['protected']|ns['avoid']|{r(x) for g in orig['test'] for x in g}
assert not blocked.intersection(map(r,train+dev))
parts={'train':train,'dev':dev}
if Path('parts.json').exists():assert read('parts.json')==parts
else:save('parts.json',parts)
print('train/dev',len(train),len(dev),'disjoint',len(set(map(r,train+dev))))
