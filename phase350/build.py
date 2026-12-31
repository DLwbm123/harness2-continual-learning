"""Use training-only contexts and frozen upstream adapters."""
from io328 import *
import shutil
src=Path('../trial349')
assert (src/'guard.exit').read_text().strip()=='0'
assert read(src/'source.json')['src']=='I'
assert read(src/out('report'))['gate']['chosen'] is None
for name in ('tmp','home','cache','output'):Path(name).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','train.json','cases.json','cohort.json',
             'output/entryn4','output/entryY','output/inputs.json','output/anchors.json'):
    dest=Path(name)
    if not dest.exists():dest.symlink_to(os.path.relpath(src/name,dest.parent))
    assert dest.samefile(src/name)
for name in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
             'options.py','roll.py','ledger.py','template.py','core.py','learn.py','distill.py','prior.py',
             'chain.py','paired.py','receipt.py','engine.py','boundary.py'):
    shutil.copyfile(src/name,name)
shutil.copyfile(Path('../trial346/sample.py'),'replies.py')
shutil.copyfile(Path('../trial346/transitions.py'),'transitions.py')
from records import harvest,panel
data=harvest()
assert panel(data)==dict(n=40,families=[17,8,15,0],parents=9)
save('examples.json',data)
print('memory',panel(data))
