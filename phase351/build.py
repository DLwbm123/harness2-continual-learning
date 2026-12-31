"""Reuse previously frozen inputs. There are no dependencies on old evaluation episodes."""
from io328 import *
import shutil
src=Path('../trial350')
assert (src/'guard.exit').read_text().strip()=='0'
for name in ('tmp','home','cache','output'):Path(name).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','train.json','cases.json','cohort.json',
             'output/entryn4','output/entryY'):
    dest=Path(name)
    if not dest.exists():dest.symlink_to(os.path.relpath(src/name,dest.parent))
    assert dest.samefile(src/name)
assert Path(weights('Y')).samefile('../trial346/output/entryI')
assert read('cohort.json')[4]==read('train.json')
assert list(map(len,read('cohort.json')))==[4,4,4,4,9]
for name in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
             'options.py','roll.py','ledger.py','template.py','core.py','learn.py',
             'chain.py','receipt.py','engine.py','trace_old.py'):
    shutil.copyfile(src/name,name)
assert (Path(weights('Y'))/'state.pt').is_file()
print('parents',list(map(len,read('cohort.json'))))

