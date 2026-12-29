"""Build from 328/329, inheriting the actor, the public simulator and the scorer."""
import json,os,shutil
from pathlib import Path
from select_rows import extract,anchors
src=Path('../trial328')
trial=Path('../trial329')
assert (trial/'guard.exit').read_text().strip()=='0' and (src/'guard.exit').read_text().strip()=='0'
assert json.loads((trial/'output/report.json').read_text())['advance']
def replace(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
for d in ('tmp','home','cache','output'):Path(d).mkdir(exist_ok=True)
for d in ('runenv','simenv','data','template.json','model','output/entryr3'):
    if not Path(d).exists():Path(d).symlink_to(os.path.relpath(src/d,Path(d).parent))
    assert Path(d).samefile(src/d)
for d in ('world.py','core.py','template.py','cards.py','learn.py','io328.py','setup.sh','sample.py'):
    if not Path(d).exists():shutil.copyfile(src/d,d)
Path('devices.py').write_text(replace((src/'devices.py').read_text(),"'encode.py'","'update.py'"))
Path('update.py').write_text(Path('distill.py').read_text())
Path('guard.py').write_text((trial/'guard.py').read_text())
s=(src/'score.py').read_text()
s=replace(s,"len(test) != 5 or any(len(group) != 4 for group in test)","[len(g) for g in test] != [4,4,0,0,8]")
s=replace(s,"for name in group}) != 20","for name in group}) != 16")
s=replace(s,"f not in range(5) or type(q) is not int or q not in range(4)","f not in (0,1,4) or type(q) is not int or q not in range(len(test[f]))")
s=replace(s,"panel.setdefault(FAMILIES[f], [None] * 4)","panel.setdefault(FAMILIES[f], [None] * len(test[f]))")
Path('score.py').write_text(s)
z={}
for arm in 'UH':
    entries,meta=extract(arm)
    z[arm]=meta
    Path('output',arm+'.json').write_text(json.dumps(entries))
Path('output/anchors.json').write_text(json.dumps(anchors()))
Path('output/support.json').write_text(json.dumps(z))
print(z)
assert all(m['n'] for m in z.values())
