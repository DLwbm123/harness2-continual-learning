"""Inherit the exact rollout/evaluation interface. The first actor releases VRAM before replay."""
from pathlib import Path
import sys

def once(src,a,b):
    assert src.count(a)==1,a
    return src.replace(a,b)

def build(source,dest):
    source,dest=Path(source),Path(dest)
    def put(name,code):
        f=dest/(name+'.py')
        compile(code,str(f),'exec')
        if f.exists():assert f.read_text()==code
        else:
            with f.open('x') as out:out.write(code)
    def read(name):return (source/(name+'.py')).read_text()
    for k in ('actor','core','admit','common','devices','guard','weighting','template','observations',
              'forecast','select_action','decide','world'):
        put(k,read(k))
    put('launcher',once(read('launcher'),'43570+int(slot)','43600+int(slot)'))
    put('oldcollect',read('collect'))
    p=once(read('paths'),'0<=r[\'sample\']<8','0<=r[\'sample\']<12')
    p=once(p,'(3221000,3222000)','(32260000,32264000)')
    p=once(p,"r['scene']*8+","r['scene']*12+")
    put('paths',p)
    p=once(read('verify'),'from decide import Table,nominate,actions','from scope import Table,nominate\nfrom decide import actions')
    p=once(p,'t=Table()','t=Table(split)')
    p=once(p,'len(bank)<=128','len(bank)<=192')
    put('verify',p)
    p=read('sample').split('def main():')[0].replace('32241000','32270000')
    put('gather',p)
    # Keep a separate assessment copy of the original receiver. Only reuse a world after
    # resetting the identical problem in the identical slot. Check public pre-action replay.
    w=read('world')
    w=once(w,'        for e in envs: e.close()\n        envs.clear()',
           '''        old=list(zip(names,envs,strict=True))
        names.clear()
        envs.clear()''')
    w=once(w,"for name in msg['ids']:","for pos,name in enumerate(msg['ids']):")
    start=w.index('            env=textworld.start(')
    end=w.index('            envs.append(env)',start)
    create=''.join('    '+line for line in w[start:end].splitlines(keepends=True))
    w=w[:start]+'''            if pos<len(old) and old[pos][0]==name:
                env=old[pos][1]
            else:
                if pos<len(old):old[pos][1].close()
'''+create+'''            names.append(name)
'''+w[end:]
    w=once(w,'        return tasks','        for _,e in old[len(envs):]:e.close()\n        return tasks')
    w=once(w,'envs=[]','envs=[]\nnames=[]')
    put('reset',w)
    put('bridge',once(read('core'),"'world.py'","'reset.py'"))

if __name__=='__main__':build(*sys.argv[1:])
