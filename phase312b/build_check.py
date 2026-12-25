"""Materialize the public simulator and the previous reward solely for a post-hoc audit."""
import ast
import sys
from pathlib import Path

def build(src,dst):
    src=Path(src)
    node=(src/'run.py').read_text()
    out={'agent.py':(src/'agent.py').read_text(),'world.py':(src/'world.py').read_text(),
         'cohort.py':(src/'cohort.py').read_text()}
    funcs={x.name:ast.get_source_segment(node,x) for x in ast.parse(node).body
           if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in ('credit','Simulator','observe')}
    assert set(funcs)=={'credit','Simulator','observe'}
    assert "('put','move')" in funcs['credit']
    assert 'random.Random(728+t)' in funcs['observe']
    out['core.py']='import sys,os,subprocess,json,random,re\n\n'+'\n\n'.join(funcs.values())+'\n'
    key="state['obs'][-3:])[-1000:]"
    assert out['agent.py'].count(key)==1
    out['longer.py']=out['agent.py'].replace(key,"state['obs'])")
    for name,source in out.items():
        compile(source,name,'exec')
        path=Path(dst)/name
        if path.exists():assert path.read_text()==source
        else:
            with path.open('x') as f:f.write(source)
if __name__=='__main__':build(*sys.argv[1:])
