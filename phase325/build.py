"""Source-only reuse. No saved episodes, fitted values, policies or scores enter this experiment."""
from pathlib import Path
import sys

def one(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def build(source,target):
    old,out=Path(source),Path(target)
    def read(k):return (old/(k+'.py')).read_text()
    def put(k,s):
        f=out/(k+'.py')
        compile(s,f.name,'exec')
        if f.exists():assert f.read_text()==s
        else:
            with f.open('x') as handle:handle.write(s)
    assert 'assert not msg.get' in read('world')
    assert 'deadline-start==28800' in read('guard') and 'n>=5000000000' in read('guard')
    for key in ('core','world','reset','bridge','admit','devices','template','common','actor','guard',
                'weighting','forecast','observations','select_action','decide'):
        put(key,read(key))
    put('launcher',one(read('launcher'),'43600+int(slot)','43800+int(slot)'))
    p=one(read('paths'),"r['role']=='B' and 0<=r['sample']<12","r['role']=='A' and 0<=r['sample']<16")
    p=one(p,'(32260000,32264000)[stream]+(r[\'scene\']*12+','(32540000,32550000)[stream]+(r[\'scene\']*16+')
    put('paths',p)

if __name__=='__main__':build(*sys.argv[1:])
