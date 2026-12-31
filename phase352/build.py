"""Use only the original training paths, notes, anchors and frozen starting points."""
from io328 import *
import shutil
src=Path('../trial350')
ref=Path('../trial346')
assert (src/'guard.exit').read_text().strip()=='0'and (ref/'guard.exit').read_text().strip()=='0'
for k in ('tmp','home','cache','output'):Path(k).mkdir(exist_ok=True)
for k in ('runenv','simenv','model','data','template.json','train.json','cases.json','cohort.json',
          'output/entryn4','output/entryY','output/inputs.json','output/anchors.json','chosen.json'):
    origin=(ref if k=='chosen.json'else src)/k
    dest=Path(k)
    if not dest.exists():dest.symlink_to(os.path.relpath(origin,dest.parent))
    assert dest.samefile(origin)
for k in ('guard.py','world.py','setup.sh','devices.py','cards.py','progress.py','advice.py',
          'options.py','roll.py','ledger.py','template.py','core.py','learn.py','distill.py','prior.py',
          'chain.py','paired.py','receipt.py','engine.py','trace_old.py'):
    shutil.copyfile(src/k,k)
assert Path(weights('Y')).samefile(ref/'output/entryI')
assert Path('cases.json').samefile(ref/'cases.json')
assert Path('output/inputs.json').samefile(ref/'output/inputs.json')
assert Path('output/anchors.json').samefile(ref/'output/anchors.json')
print('source',len(read('cases.json')),len(read('chosen.json')),len(read(out('inputs'))['edges']))

