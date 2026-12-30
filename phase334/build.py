"""Construct the isolated goal model alongside an unchanged executor."""
from io328 import *
import shutil
s=Path('../trial333')
assert (s/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3'):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(s/name,d.parent))
    assert d.samefile(s/name)
for name in ('template.py','world.py','core.py','devices.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','learn.py','setup.sh','parts.json','prepare.py',
             'roll.py','panel.py','turns.py','distill.py'):
    if not Path(name).exists():shutil.copyfile(s/name,name)
from goals import examples
x=examples()
assert all(z['text'] for z in x)
save(out('examples'),x)
print('rows',len(x),sum(z['text']!='KEEP' for z in x))
