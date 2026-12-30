"""Set up an isolated training-only run on existing, read-only inputs."""
from io328 import *
import shutil
src=Path('../trial344')
assert (src/'guard.exit').read_text().strip()=='0'
for key in ('home','tmp','cache','output'):Path(key).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','train.json','chosen.json',
             'output/entryn4','output/entryM0','output/anchors.json','output/rowsM.json','output/selection.json'):
    xi=src/name
    dest=Path(name)
    if not dest.exists():dest.symlink_to(os.path.relpath(xi,dest.parent))
    assert dest.samefile(xi)
for name in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
             'options.py','roll.py','engine.py','ledger.py','template.py','core.py','learn.py','distill.py'):
    shutil.copyfile(src/name,name)
shutil.copyfile(src/'update.py','prior.py')
from pairing import states
cases=states()
save('cases.json',cases)
print('public prefixes',len(cases),'action records',sum(len(x['accepted']) for x in cases))
