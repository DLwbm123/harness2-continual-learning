"""Use only the completed training-side comparison. Fit no new weights."""
from io328 import *
import shutil
s=Path('../trial336')
assert (s/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3','output/entryl'):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(s/name,d.parent))
    assert d.samefile(s/name)
for name in ('template.py','world.py','core.py','devices.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','goals.py','setup.sh','parts.json','prepare.py',
             'roll.py','panel.py','turns.py','duration.py','timer.json','actor.py','utility.json','search.py'):
    if not Path(name).exists():shutil.copyfile(s/name,name)
from prepare import form
from advice import _track
from collections import Counter
pattern=form()
save('form.json',pattern)
def diagnose(row):
    goal=row['goal']
    obj,dest=goal.split()[2],goal.split()[-1].rstrip('.')
    single=pattern.format(obj,dest)
    pre=[]
    c=Counter()
    for z,plan in zip(row['steps'],row['notes']):
        flag=_track(pre,z['menu'])[2].startswith(obj+' ')
        c['n']+=1
        c['hold']+=int(flag)
        c['equal']+=int((single if flag else '')==plan)
        c['hold_equal']+=int(flag and plan==single)
        c['not_held_active']+=int(not flag and bool(plan))
        pre.append(z)
    c['all_equal']=int(c['equal']==c['n'])
    return c
z={}
for tag in ('J','P'):
    rows=[x for j in (0,8,16) for x in read(s/out(tag+str(j)))['rows']]
    z[tag]=sum(map(diagnose,rows),Counter())
save(out('previous'),z)
print(z)
