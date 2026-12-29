"""Use the same 332 public worker and same handoff states."""
from io328 import *
import shutil
s=Path('../trial332')
assert (s/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3','output/entryF'):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(s/name,d.parent))
    assert d.samefile(s/name)
for name in ('template.py','world.py','core.py','devices.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','learn.py','setup.sh','parts.json','output/anchors.json','prepare.py'):
    if not Path(name).exists():shutil.copyfile(s/name,name)
shutil.copyfile('../trial331/distill.py','distill.py')
def sub(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
Path('roll.py').write_text(sub((s/'roll.py').read_text(),'5310000+','9310000+'))
text=(s/'sample.py').read_text().split('def main():')[0]
text=sub(text,'def batch(e,items,net,project,training,pattern):',
        'def batch(e,items,net,project,training,pattern,base_seed):')
text=sub(text,'assert training or not project','assert not (training and project)')
text=sub(text,'if project:\n','if project or training:\n')
text=sub(text,'(6320000 if training else 7320000)','base_seed')
text=sub(text,'req.append((s,q,key,project))','req.append((s,q if project else p,key,training))')
text=sub(text,'pos.append((i,p))','pos.append((i,p,q))')
text=sub(text,'for (i,p),v in','for (i,p,q),v in')
text=sub(text,"if project:s['rows'].append(dict(p=e.tokens(p),y=y,c=e.tokens('Action: '+act)))",
         "if training and y:s['rows'].append(dict(p=e.tokens(p),m=e.tokens(q),y=y))")
Path('turns.py').write_text(text)
from panel import training
pairs=training()
print('prefixes',len(pairs),'questions',len(set(d['q'] for d in pairs)))
assert len(pairs)>0
