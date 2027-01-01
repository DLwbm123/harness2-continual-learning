"""Reuse the original protected paths and unassisted trajectory interface."""
from io328 import *
import shutil
base=Path('../trial357')
assert (base/'guard.exit').read_text().strip()=='0'
for key in ('tmp','home','cache','output'):Path(key).mkdir(exist_ok=True)
for key in ('runenv','simenv','model','data','template.json','train.json','cases.json','cohort.json',
            'output/entryG4','output/anchors.json'):
    origin=base/key
    dest=Path(key)
    if not dest.exists():dest.symlink_to(os.path.relpath(origin,dest.parent))
    assert dest.samefile(origin)
old=Path('../trial343')
assert (old/'guard.exit').read_text().strip()=='0'
for key in ('form.json','output/entryr3'):
    origin=old/key
    dest=Path(key)
    if not dest.exists():dest.symlink_to(os.path.relpath(origin,dest.parent))
    assert dest.samefile(origin)
for name in ('guard.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
          'options.py','roll.py','ledger.py','template.py','core.py','learn.py','distill.py','prior.py',
          'chain.py','receipt.py','engine.py','trace_old.py','records.py'):
    shutil.copyfile(base/name,name)
shutil.copyfile(base/'world.py','backend.py')
assert read('cohort.json')[4]==read('train.json')
assert Path(weights('G4')).samefile(Path('../trial351/output/entryG4'))
print('available',len(read('train.json')))
