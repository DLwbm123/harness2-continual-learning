"""Select previously unallocated parents by identifier, without reading observations."""
from io328 import *
import shutil
src=Path('../trial338')
assert (src/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3','output/entrya','output/entryn4'):
    target=(Path('../trial337') if name in ('output/entrya','output/entryn4') else src)/name
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(target,d.parent))
    assert d.samefile(target)
for name in ('template.py','world.py','core.py','devices.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','goals.py','setup.sh','parts.json','prepare.py',
             'roll.py','panel.py','turns.py','duration.py','actor.py'):
    if not Path(name).exists():shutil.copyfile(src/name,name)
shutil.copyfile('../trial328/score.py','replay.py')
code=(src/'sample.py').read_text()
code=code[code.index('def rescue('):code.index('def describe(')]
assert code.count("'r3'")==1 and code.count('need,prompts):')==1
code=code.replace('need,prompts):','need,prompts,net):').replace("'r3'",'net')
Path('repair.py').write_text('from actor import SamplingParams\nimport string\n'+code)
ns={}
code=Path('../trial337/split.py').read_text().split("used=ns['past']")[0]
assert 'assert len(prior)==750' in code and 'def draw(' not in code
exec(compile(code,'<previous>','exec'),ns)
room=ns['room']
seen={x for group in read('../trial337/split.json')['test'] for x in group}
prior=ns['prior']|{x.split('/')[0] for x in seen}
assert len(prior)==770
original=ns['ns']
allowed=original['past']|set(map(room,ns['mid']['train']))
panel=sorted(w for r in allowed for n,w in original['pool'][0].get(r,{}).items() if n not in prior)
assert len(panel)==len({x.split('/')[0] for x in panel})==10
rooms=set(map(room,panel))
assert len(rooms)==6 and rooms<=allowed
assert not rooms & (original['avoid']|original['protected']|set(map(room,seen)))
assert not {x.split('/')[0] for x in panel} & prior
if Path('panel.json').exists():assert read('panel.json')==panel
else:save('panel.json',panel)
print('excluded',len(prior),'new parents',len(panel),'layouts',len(rooms))
