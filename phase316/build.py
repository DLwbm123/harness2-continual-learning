"""Use a materialized 315 run, including its physical-device gate and resource guard."""
from pathlib import Path
import sys

def edit(code,src,dst):
    assert code.count(src)==1,src
    return code.replace(src,dst)

def build(origin,target):
    a,b=Path(origin),Path(target)
    def put(name,code):
        path=b/(name+'.py')
        compile(code,path.name,'exec')
        if path.exists():assert path.read_text()==code
        else:
            with path.open('x') as f:f.write(code)
    def read(name):return (a/(name+'.py')).read_text()
    for name in ('devices','admit','common','launcher','generator','measure','template','world','core','cohort'):
        put(name,read(name))
    assert '3584*1024*1024' in read('generator') and "os.environ['STREAM']" in read('measure')
    put('guard',edit(read('guard'),'deadline-start==64800','deadline-start==82800'))
    src=read('check')
    pre,sep,tail=src.partition('    assert all((OUT/')
    assert sep and 'os.environ' in tail
    src=pre+"    os.environ['CELL']=slot\n    from core import Simulator\n"+tail.split('    from core import Simulator\n')[1]
    src=edit(src,'for i in range(4) for f in range(6)','for i in range(14) for f in range(6)')
    src=edit(src,'in items})==24','in items})==84')
    src=edit(src,'range(0,len(items),8)','range(24,len(items),8)')
    src=edit(src,'assert len(rows)==8','assert len(rows)==len(chosen)')
    src=edit(src,"base+8,'of',len(items)","base+len(chosen)-24,'of',60")
    put('check',src)

if __name__=='__main__':build(*sys.argv[1:])
