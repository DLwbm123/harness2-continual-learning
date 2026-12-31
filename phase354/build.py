"""Prepare a new independent run. No evaluation records are imported."""
from io328 import *
import shutil
from records import source,harvest,select
base=Path('../trial352')
for root in (base,Path('../trial351')):
    assert (root/'guard.exit').read_text().strip()=='0'
for key in ('tmp','home','cache','output'):Path(key).mkdir(exist_ok=True)
for key in ('runenv','simenv','model','data','template.json','train.json','cases.json','cohort.json',
            'output/entryY','output/entryG4','output/anchors.json'):
    origin=(Path('../trial351')if key=='output/entryG4'else base)/key
    dest=Path(key)
    if not dest.exists():dest.symlink_to(os.path.relpath(origin,dest.parent))
    assert dest.samefile(origin)
for name in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
          'options.py','roll.py','ledger.py','template.py','core.py','learn.py','distill.py','prior.py',
          'chain.py','receipt.py','engine.py','trace_old.py'):
    shutil.copyfile(base/name,name)
assert read('cohort.json')[4]==read('train.json')
pool=harvest(source());sample=select(pool)
assert len(pool)==134 and len(sample)==62
assert {z['q']for z in sample}==set(range(9))-{6}
save('examples.json',sample)
print('panel',len(pool),len(sample))
