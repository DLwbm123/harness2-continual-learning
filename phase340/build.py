"""Only frozen public-feedback traces are needed, no simulator and no ground truth."""
from io328 import *
import shutil
from collections import Counter
s=Path('../trial338')
a=Path('../trial339')
assert all((x/'guard.exit').read_text().strip()=='0' for x in (s,a))
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','model','template.json','output/entryr3'):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(s/name,d.parent))
    assert d.samefile(s/name)
for name in ('template.py','core.py','devices.py','guard.py','cards.py','options.py','advice.py','form.json','setup.sh'):
    if not Path(name).exists():shutil.copyfile(s/name,name)
src=(s/'engine.py').read_text()
assert src.count('self.sim=Simulator()')==1
Path('engine.py').write_text(src.replace('self.sim=Simulator()','self.sim=None'))
src=(a/'repair.py').read_text()
assert src.count('from actor import SamplingParams')==1
Path('repair.py').write_text(src.replace('from actor import SamplingParams','from vllm import SamplingParams'))
from panel import select
rows=select(s)
assert len(rows)==80 and sum(x['done'] for x in rows)==29
assert [len({x['q'] for x in rows if x['done']==d}) for d in (0,1)]==[9,8]
if Path('panel.json').exists():assert read('panel.json')==rows
else:save('panel.json',rows)
print(Counter((x['q'],x['done']) for x in rows))
