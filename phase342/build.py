"""Reuse immutable training resources only. No score reader."""
from io328 import *
import shutil
from collections import Counter

for n in [328,331,336,337,340,341]:
    assert Path(f'../trial{n}/guard.exit').read_text().strip()=='0'
for name in ('home','tmp','cache','output'):Path(name).mkdir(exist_ok=True)
for n,names in [(328,['runenv','simenv','data','model','template.json','output/entrya','output/entryr3']),
                (336,['utility.json']),(340,['form.json'])]:
    for name in names:
        src=Path(f'../trial{n}',name)
        dst=Path(name)
        if not dst.exists():dst.symlink_to(os.path.relpath(src,dst.parent))
        assert dst.samefile(src)
for n,names in [(341,['template.py','core.py','world.py','guard.py','setup.sh','devices.py','engine.py','cards.py']),
                (336,['options.py','advice.py','search.py','progress.py','roll.py'])]:
    for name in names:shutil.copyfile(Path(f'../trial{n}',name),name)
# Public training identifiers are the only inputs to the new interactive runs.
parts=read('../trial331/parts.json')
train=parts['train']
def room(x):return x.split('/')[0].rsplit('-',1)[-1]
assert len(set(x.split('/')[0] for x in train))==len(train)==9
assert len(set(map(room,train)))==4
assert not set(map(room,train)).intersection(map(room,parts['dev']))
assert train==read('../trial337/split.json')['train'][4]
save('train.json',train)
assert read('form.json').count('{}')==2
print('training parents',len(train),'room counts',sorted(Counter(map(room,train)).values()))
from measure import previous
save(out('prior'),previous())
