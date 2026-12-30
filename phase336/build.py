"""Materialize the fixed upstream planning and sampling interfaces."""
from io328 import *
import shutil
s=Path('../trial335')
assert (s/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3','output/entryl'):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(s/name,d.parent))
    assert d.samefile(s/name)
for name in ('template.py','world.py','core.py','devices.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','goals.py','setup.sh','parts.json','prepare.py',
             'roll.py','panel.py','turns.py','duration.py','timer.json'):
    if not Path(name).exists():shutil.copyfile(s/name,name)
shutil.copyfile(s/'sample.py','actor.py')
from search import fit
stats=fit()
save(out('fit'),stats)
print(stats)
