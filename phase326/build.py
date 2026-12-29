"""Reuse the same public greedy executor with two separate simulators. No stored parameter update."""
from pathlib import Path
import sys

def one(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def build(src,probe,dst):
    src,probe,dst=map(Path,(src,probe,dst))
    def read(k,folder=src):return (folder/(k+'.py')).read_text()
    def put(k,s):
        path=dst/(k+'.py')
        compile(s,path.name,'exec')
        if path.exists():assert path.read_text()==s
        else:
            with path.open('x') as f:f.write(s)
    assert 'assert not msg.get' in read('world') and 'assert not msg.get' not in read('judge')
    for key in ('core','world','judge','receiver','select_action','forecast','observations','weighting',
                'common','paths','devices','admit','template'):
        put(key,read(key))
    put('generator',one(read('generator'),'from measure import add,run,ROLE,OUTPUT',
                       'from interface import add,ROLE,OUTPUT'))
    s=read('practice',probe)
    section=s[s.index('def proposal('):s.index('def collect(')]
    s='from template import pick\nfrom weighting import capture\n\n'+section
    put('alternate',one(s,'32520000+','32620000+'))
    put('launcher',one(read('launcher'),'43650+int(slot)','43850+int(slot)'))
    s=one(read('guard'),'deadline-start==82800','deadline-start==57600')
    s=one(s,'usage()<15000000000','usage()<6000000000')
    put('guard',one(s,'n>=15000000000','n>=6000000000'))

if __name__=='__main__':build(*sys.argv[1:])
