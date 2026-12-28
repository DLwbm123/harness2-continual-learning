"""Use the same public simulator, agent, credit, resources and new independent sampling seeds."""
from pathlib import Path
import sys

def build(src,dest):
    src,dest=Path(src),Path(dest)
    for file in ('guard','run','common','devices','launcher','core','world','template','admit',
                 'selector','select_action','forecast','observations','branch','sample'):
        code=(src/(file+'.py')).read_text()
        if file=='branch':
            assert code.count('3200000+j*4096')==1
            code=code.replace('3200000+j*4096','4321000+j*4096')
        if file=='launcher':
            code=code.replace('43510+int(slot)','43540+int(slot)')
        if file=='sample':
            code=code[:code.index('def split(cases):')]
            code=code[:code.index('    def vote(')]+code[code.index('    def draw('):]
            code=code.replace('from selector import decide,paired','')
            file='engine'
        compile(code,file,'exec')
        q=dest/(file+'.py')
        if q.exists():assert q.read_text()==code
        else:
            with q.open('x') as f:f.write(code)

if __name__=='__main__':build(*sys.argv[1:])
