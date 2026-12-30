"""Reuse the previous stage's immutable training resources, with one current adapter."""
from io328 import *
import shutil
src=Path('../trial342')
assert (src/'guard.exit').read_text().strip()=='0' and (src/'sealed').is_file()
for name in ('home','tmp','cache','output'):Path(name).mkdir(exist_ok=True)
for name in ('runenv','simenv','data','model','template.json','output/entryr3','form.json'):
    dest=Path(name)
    if not dest.exists():dest.symlink_to(os.path.relpath(src/name,dest.parent))
    assert dest.samefile(src/name)
for name in ('template.py','core.py','world.py','guard.py','setup.sh','devices.py','engine.py','cards.py',
             'options.py','advice.py','roll.py','progress.py'):
    shutil.copyfile(src/name,name)
train=read(src/'train.json')
assert train==read('../trial331/parts.json')['train']
assert len(set(x.split('/')[0] for x in train))==len(train)==9
assert len(set(x.split('/')[0].rsplit('-',1)[-1] for x in train))==4
assert read('form.json').count('{}')==2
save('train.json',train)
from panel import extract
save('panel.json',extract(train))
