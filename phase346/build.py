"""Reuse the training-only paths and the two frozen policies for collecting reasoning."""
from io328 import *
import shutil
src=Path('../trial345')
assert (src/'guard.exit').read_text().strip()=='0'
for key in ('home','tmp','cache','output'):Path(key).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','train.json','cases.json','chosen.json',
             'output/entryn4','output/entryP','output/anchors.json'):
    dest=Path(name)
    if not dest.exists():dest.symlink_to(os.path.relpath(src/name,dest.parent))
    assert dest.samefile(src/name)
for name in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
             'options.py','roll.py','engine.py','ledger.py','template.py','core.py','learn.py','distill.py',
             'prior.py','chain.py'):
    shutil.copyfile(src/name,name)
from transitions import extract
transfers=extract(read('chosen.json'),read('cases.json'))
save('edges.json',transfers)
print('training edges',len(transfers))
