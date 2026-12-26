"""Materialize common interface code from previous releases. Do not rewrite prior runs."""
from pathlib import Path
import sys

def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def write(dest,name,code):
    compile(code,name,'exec')
    dst=dest/name
    if dst.exists():assert dst.read_text()==code
    else:
        with dst.open('x') as f:f.write(code)

def build(origin,evaluation,dest):
    origin,evaluation,dest=map(Path,(origin,evaluation,dest))
    for k in ['agent.py','world.py','cohort.py','core.py','template.py']:
        write(dest,k,(origin/k).read_text())
    for k in ['admit.py','measure.py']:
        write(dest,k,(evaluation/k).read_text())
    s=(evaluation/'text_eval.py').read_text().split("if __name__=='__main__':")[0]
    assert '3129800+index' in (dest/'measure.py').read_text()
    s=change(s,'gpu_memory_utilization=.66','gpu_memory_utilization=.40')
    s=change(s,"str(Path('entry'+ROLE).resolve())","str(policy(os.environ['SLOT'],2).resolve())")
    s=change(s,"'warm'+ROLE+'.json'","'warm'+os.environ['SLOT']+'.json'")
    s=change(s,"from template import render,pick","from template import render,pick\nfrom common import policy")
    write(dest,'generator.py',s)
    g=(origin/'guard.py').read_text()
    g=change(g,'deadline-start==82800 and 0<=time.time()-start<82000',
             'deadline-start==21600 and 0<=time.time()-start<deadline-start-150')
    write(dest,'guard.py',g)

if __name__=='__main__':build(*sys.argv[1:])
