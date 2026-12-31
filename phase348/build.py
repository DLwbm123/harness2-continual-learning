"""Prepare an independent training-only study from the frozen sources."""
from io328 import *
import shutil
src=Path('../trial346')
assert (src/'guard.exit').read_text().strip()=='0'
for key in ('home','tmp','cache','output'):Path(key).mkdir(exist_ok=True)
for key in ('runenv','simenv','model','data','template.json','train.json','cases.json','output/entryn4',
            'output/entryI','output/anchors.json','output/inputs.json','form.json'):
    old=src/key if key!='form.json' else Path('../trial343/form.json')
    dest=Path(key)
    if not dest.exists():dest.symlink_to(os.path.relpath(old,dest.parent))
    assert dest.samefile(old)
for name in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
             'options.py','roll.py','engine.py','ledger.py','template.py','core.py','learn.py','distill.py',
             'prior.py','chain.py','transitions.py'):
    shutil.copyfile(src/name,name)
shutil.copyfile(src/'sample.py','history.py')
shutil.copyfile(src/'update.py','paired.py')
from goals import create
cases=create()
save('requests.json',cases)
print('originals and alternatives',len(cases),len({x['key'] for x in cases}))
