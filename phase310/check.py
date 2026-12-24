"""Regression examples from public action grammar. Synthetic entities, no private state."""
import ast,re,sys,json
from pathlib import Path
from prepare import render

def reader(src):
    unit=ast.parse(src)
    tree=ast.Module([x for x in unit.body if isinstance(x,ast.FunctionDef) and x.name=='credit'],[])
    assert len(tree.body)==1
    scope={}
    exec(compile(tree,'reward','exec'),scope)
    return scope['credit']

def apply(fn,goal,commands):
    s=dict(words=set(re.findall(r'[a-z0-9]+',goal.lower())),value=0.,held=None,taken=set(),
           changed=set(),placed=set(),evidence=[])
    trace=[]
    for a in commands:
        fn(s,a)
        trace.append(s['value'])
    return trace

def verify(folder):
    old=reader((folder/'run.py').read_text())
    new=reader(render(folder))
    a='take apple 1 from shelf 1'
    m='move apple 1 to table 1'
    wrong='move apple 1 to shelf 2'
    first='put a apple in table.'
    examples=[
        (first,[a,m],.5,1.),
        (first,[a,wrong],.5,.5),
        (first,[a,'move orange 1 to table 1'],.5,.5),
        (first,['take orange 1 from shelf 1','move orange 1 to table 1'],0.,0.),
        ('put a hot apple in table.',[a,'heat apple 1 with microwave 1',m],2/3,1.),
        ('cool some apple and put it in table.',[a,'cool apple 1 with fridge 1',m],2/3,1.),
        ('put a clean apple in table.',[a,'clean apple 1 with sinkbasin 1',m],2/3,1.),
        ('put a hot apple in table.',[a,m],1/3,1/3),
        ('put a clean apple in table.',[a,'cool apple 1 with fridge 1',m],1/3,1/3),
        ('look at apple under the desklamp.',[a,'use desklamp 1'],1.,1.),
        ('find two apple and put them in table.',[a,m,'take apple 2 from shelf 2','move apple 2 to table 1'],.5,1.),
        ('put two apple in table.',[a,m,'take apple 1 from table 1',m],.25,.5),
    ]
    for goal,acts,x,y in examples:
        old_trace=apply(old,goal,acts)
        new_trace=apply(new,goal,acts)
        assert old_trace[-1]==x and new_trace[-1]==y,(old_trace,new_trace)
    return dict(passed=len(examples),changed=sum(x!=y for *_,x,y in examples))

if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]))))
