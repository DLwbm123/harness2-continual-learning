"""Reuse only artifacts needed for matching the previous training and execution protocols."""
from io328 import *
import shutil
for n in (344,345,346):
    assert Path(f'../trial{n}/guard.exit').read_text().strip()=='0'
src=Path('../trial344')
for q in ('home','tmp','cache','output'):Path(q).mkdir(exist_ok=True)
for key in ('runenv','simenv','model','data','template.json','train.json','output/entryn4',
            'output/entryR4','output/entryC4','output/entryI0'):
    old=Path('../trial346/output/entryI') if key=='output/entryI0' else src/key
    dest=Path(key)
    if not dest.exists():dest.symlink_to(os.path.relpath(old,dest.parent))
    assert dest.samefile(old)
for name in ('template.py','core.py','guard.py','world.py','setup.sh','devices.py','cards.py','progress.py',
             'advice.py','options.py','roll.py','engine.py','repair.py','learn.py','replay.py'):
    shutil.copyfile(src/name,name)
assert read('train.json')==read('../trial346/train.json') and len(read('train.json'))==9
assert read('output/entryI0/stats.json')['updates']==96
assert all(read('output/entry'+x+'/stats.json')['update'] for x in ('R4','C4'))
print('training parents',len(read('train.json')))
