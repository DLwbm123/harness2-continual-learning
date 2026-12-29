"""Rebuild the two-arm teaching worker from the previous trials."""
from io328 import *
import shutil
s=Path('../trial331')
assert (s/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3'):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(s/name,d.parent))
    assert d.samefile(s/name)
for name in ('template.py','world.py','core.py','devices.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','learn.py','setup.sh','parts.json','output/anchors.json'):
    if not Path(name).exists():shutil.copyfile(s/name,name)
shutil.copyfile(s/'sample.py','roll.py')
text=(s/'distill.py').read_text()
assert text.count('lr=RATE,')==1
Path('update.py').write_text(text.replace('lr=RATE,','lr=1.e-4,'))
from prepare import held,form,layout
train=held('train')
assert len(train)==38 and len({layout('train',x['q']) for x in train})==4
assert set(layout('train',q) for q in range(9)).isdisjoint(layout('dev',q) for q in range(9))
print('train',len(train),'template',form())
