"""Freeze reused artifacts, extend the last training stage and the evaluation shape."""
from io328 import *
import shutil
a=Path('../trial328')
b=Path('../trial336')
assert (a/'guard.exit').read_text().strip()=='0' and (b/'guard.exit').read_text().strip()=='0'
assert read(b/'output/report.json')['summary']['passed']
for k in ('home','tmp','cache','output'):Path(k).mkdir(exist_ok=True)
def link(name,src):
    d=Path(name)
    if not d.exists():d.symlink_to(os.path.relpath(src/name,d.parent))
    assert d.samefile(src/name)
for name in ('runenv','simenv','model','data','template.json','output/entryr3','output/entryl'):link(name,b)
for name in ('index','output/entrya','output/entryk2','output/entryk3'):link(name,a)
for name in ('template.py','world.py','core.py','guard.py','cards.py','engine.py',
             'progress.py','options.py','advice.py','goals.py','setup.sh','prepare.py',
             'roll.py','panel.py','turns.py','duration.py','timer.json','actor.py','utility.json'):
    if not Path(name).exists():shutil.copyfile(b/name,name)
for name in ('devices.py','learn.py'):
    if not Path(name).exists():shutil.copyfile(a/name,name)
for name in ('g3','notes0','notes1','notes2'):
    link('output/'+name+'.json',a)
def sub(text,x,y):
    assert text.count(x)==1,x
    return text.replace(x,y)
enc=sub((a/'encode.py').read_text(),'1<=stage<=3','1<=stage<=4')
Path('encode.py').write_text(enc)
s=(b/'search.py').read_text()
s=s[:s.index('def fit():')]+s[s.index('def offer('):]
s=sub(s,"    assert g\n    obj,dest=g[1],g[2]",'''    if not g:
        import re
        g=re.fullmatch(r"(?:put|place) (?:a|an|some) ([\\w-]+) (?:in/on|on/in|in|on|into|to) (?:the )?([\\w-]+)[.!]?",s['goal'].lower())
    if not g:return '',''
    obj,dest=g[1],g[2]''')
Path('search.py').write_text(s)
s=(a/'score.py').read_text()
s=sub(s,'len(test) != 5 or any(len(group) != 4 for group in test)','[len(g) for g in test]!=[8,0,0,0,12]')
s=sub(s,'f not in range(5) or type(q) is not int or q not in range(4)','f not in (0,4) or type(q) is not int or q not in range(len(test[f]))')
s=sub(s,'panel.setdefault(FAMILIES[f], [None] * 4)','panel.setdefault(FAMILIES[f], [None] * len(test[f]))')
Path('score.py').write_text(s)
assert read(a/'sealed')['paths']['M']==read(a/'sealed')['paths']['R']
print('upstream frozen')
