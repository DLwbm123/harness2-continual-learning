"""Use the existing, locally installed frozen actor and two-device supervisor."""
from pathlib import Path
import sys

def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def build(old,actor,dest):
    old,actor,dest=map(Path,(old,actor,dest))
    def put(p,s):
        compile(s,p,'exec')
        f=dest/p
        if f.exists():assert f.read_text()==s
        else:
            with f.open('x') as out:out.write(s)
    for key in ('core','world','common','admit','devices','launcher','guard','template',
                'forecast','observations','select_action','weighting','actor'):
        src=actor if key in ('actor','weighting') else old
        s=(src/(('sample' if key=='actor' else key)+'.py')).read_text()
        if key=='launcher':s=once(s,'43540+int(slot)','43570+int(slot)')
        if key=='guard':
            s=once(s,'deadline-start==21600','deadline-start==28800')
            s=once(s,"device+'.done'","device+'.'+Path('part').read_text().strip()+'.done'")
        if key=='world':assert "assert not msg.get('audit',False)" in s
        put(key+'.py',s)

if __name__=='__main__':build(*sys.argv[1:])
