"""Reuse immutable training artefacts. Never follow an evaluation file or a development manifest."""
import sys
from pathlib import Path
import json

def one(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def build(source,target):
    a,b=Path(source),Path(target)
    assert json.loads((b/'eligible.json').read_text())==dict(complete=True,pass_all=False)
    assert int((a/'guard.exit').read_text())==0
    for dst,src in [('train.json','train.json')]+[
            (f'output/{arm}.{j}.{ext}',f'output/{arm}.{j}.{ext}')
            for arm in '0123' for j in range(0 if arm=='0' else 1,6)
            for ext in ('rows','sample','prior','review','update','update.ok','pairs')]+[
            (f'output/entry1.{i}',f'output/entry1.{i}') for i in (3,4,5,6)]:
        f=a/src
        assert f.exists()
        path=b/dst
        if path.is_symlink():assert path.samefile(f)
        else:path.symlink_to(f.resolve())
    def read(k):return (a/(k+'.py')).read_text()
    def put(k,s):
        dst=b/(k+'.py')
        compile(s,dst.name,'exec')
        if dst.exists():assert dst.read_text()==s
        else:
            with dst.open('x') as out:out.write(s)
    for key in ('core','world','reset','bridge','paths','admit','devices','template','common',
                'weighting','forecast','observations','select_action','decide','effects','agent','rules'):
        put(key,read(key))
    for k,src in [('actor','sample'),('memory','review'),('reference','update')]:put(k,read(src))
    put('launcher',one(read('launcher'),'43650+int(slot)','43700+int(slot)'))
    s=one(read('guard'),'deadline-start==82800','deadline-start==21600')
    assert 'usage()<15000000000' in s and 'n>=15000000000' in s
    s=s.replace('usage()<15000000000','usage()<5000000000').replace('n>=15000000000','n>=5000000000')
    put('guard',s)

if __name__=='__main__':build(*sys.argv[1:])
