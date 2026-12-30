"""Use only frozen policies and public past training transitions."""
from io328 import *
import shutil
s=Path('../trial334')
assert (s/'guard.exit').read_text().strip()=='0'
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
for name in ('runenv','simenv','model','data','template.json','output/entryr3','output/entryl'):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(s/name,d.parent))
    assert d.samefile(s/name)
for name in ('template.py','world.py','core.py','devices.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','goals.py','setup.sh','parts.json','prepare.py',
             'roll.py','panel.py','turns.py'):
    if not Path(name).exists():shutil.copyfile(s/name,name)
def sub(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
text=(s/'sample.py').read_text()
text=sub(text,'import devices','import devices\nfrom duration import advance')
text=sub(text,'    counts=[0,0]',"    counts=[0,0]\n    policy=read('timer.json') if arm=='C' else None")
text=sub(text,'drafts=decide(e,states,live,arm,counts)',"""drafts=decide(e,states,live,'L' if arm=='C' else arm,counts)
        if policy is not None:
            drafts=[advance(states[i],g,policy) for i,g in zip(live,drafts,strict=True)]""")
text=sub(text,'        if full:row.update(strict',"""        row.update({k:s.get(k,0) for k in ('kept','prevented','overruled')})
        if full:
            target=s['goal'].split()[2]
            row['take']=len({z['act'].split()[2] for z in s['steps'] if z['act'].startswith('take '+target+' ')})
        if full:row.update(strict""")
text=sub(text,'9840000','10840000')
text=sub(text,'9740000','10740000')
text=sub(text,'j in range(3)','j in range(4)')
text=sub(text,'assert len(items)==24','assert len(items)==32')
text=sub(text,"arm in 'NUL'","arm in 'NULC'")
Path('sample.py').write_text(text)
from duration import prepare
stats=prepare()
save(out('fit'),stats)
print(stats)
