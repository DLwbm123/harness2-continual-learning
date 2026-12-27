"""Reuse the existing two-device launcher and limit each worker to two host threads."""
from pathlib import Path
import sys

def once(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)

def build(src,former,dest):
    src,former,dest=map(Path,(src,former,dest))
    for name in ('common','core','world','launcher','devices','admit','guard','template',
                 'select_action','forecast','observations'):
        where=former if name in ('select_action','forecast','observations') else src
        code=(where/(name+'.py')).read_text()
        if name=='core':
            code=once(code,'range(4)','range(1)')
            assert code.count('i::4')==2
            code=code.replace('i::4','i::1')
        if name=='guard':
            code=once(code,'deadline-start==82800','deadline-start==21600')
            assert code.count('39000000000')==2
            code=code.replace('39000000000','5000000000')
            code=once(code,"['timeout','-k','20s',remaining,'./runenv/bin/python'",
                      "['timeout','-k','20s',remaining,'nice','-n','10','taskset','-c',Path('cores'+device).read_text().strip(),'./runenv/bin/python'")
            code=once(code,'if all(x is not None for x in exits.values()):break',
                      'if any(exits.values()) or all(x is not None for x in exits.values()):break')
        if name=='launcher':
            code=once(code,'43390+int(slot)','43510+int(slot)')
        if name=='world':
            code=once(code,"if msg['op']=='start':","assert not msg.get('audit',False)\n    if msg['op']=='start':")
        compile(code,name,'exec')
        p=dest/(name+'.py')
        if p.exists():assert p.read_text()==code
        else:
            with p.open('x') as f:f.write(code)

if __name__=='__main__':build(*sys.argv[1:])
