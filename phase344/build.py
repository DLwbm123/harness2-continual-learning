"""Prepare a new guarded run. No held-out trajectories or grades enter selection."""
from io328 import *
import shutil
for n in (328,330,331,337,339,342,343):
    assert Path(f'../trial{n}/guard.exit').read_text().strip()=='0'
src=Path('../trial343')
for name in ('home','tmp','cache','output'):Path(name).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3','output/entryn4','output/anchors.json'):
    home={ 'output/entryn4':337, 'output/anchors.json':331 }.get(name,343)
    old=Path(f'../trial{home}',name)
    dst=Path(name)
    if not dst.exists():dst.symlink_to(os.path.relpath(old,dst.parent))
    assert dst.samefile(old)
for name in ('template.py','core.py','guard.py','world.py','setup.sh','devices.py','cards.py','progress.py',
             'advice.py','options.py','roll.py','engine.py'):
    shutil.copyfile(src/name,name)
for n,name in [(328,'learn.py'),(330,'distill.py'),(339,'replay.py'),(339,'repair.py')]:
    shutil.copyfile(Path(f'../trial{n}',name),name)
def adjust(f,token,repl):
    p=Path(f)
    s=p.read_text()
    assert s.count(token)==1,(f,token)
    p.write_text(s.replace(token,repl))
adjust('repair.py','from actor import SamplingParams','from engine import SamplingParams')
adjust('devices.py',"'encode.py'","'encode.py','update.py'")
adjust('engine.py','seeds[i]=23290000+',"seeds[i]=int(os.environ['SEEDBLOCK'])+")
shutil.copyfile(src/'measure.py','ledger.py')
train=read(src/'train.json')
assert train==read('../trial337/split.json')['train'][4]
assert len(train)==9 and len(read('output/anchors.json'))==16
def layout(x):return x.split('/')[0].rsplit('-',1)[1]
assert len(set(map(layout,train)))==4
save('train.json',train)
from experience import select
records,summary=select()
save('chosen.json',records)
save(out('selection'),summary)
print('parent coverage',summary)
