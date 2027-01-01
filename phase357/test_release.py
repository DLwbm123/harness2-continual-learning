"""Check the prefix-coupling shortcut against full execution on a deterministic toy simulator."""
from pathlib import Path
import ast
import random

def check():
    root=Path(__file__).resolve().parent
    src=ast.parse((root/'sample.py').read_text())
    keep=[x for x in src.body if isinstance(x,ast.FunctionDef)and x.name in ('restore','score','nodes','release')]
    def credit(goal,hist):
        return int(goal)+int('win' in hist)
    menu=['a','b','c','d','win']
    def step(a):
        return dict(act=a,menu=menu,after=None if a=='win'else menu,valid=True)
    def make(e,items):
        return [dict(goal='1',steps=[],menu=menu,end=False,invalid=False)for _ in items]
    def send(e,ss,a):
        for s,v in zip(ss,a,strict=True):
            if v is None:continue
            assert not s['end']
            s['steps'].append(step(v));s['end']=v=='win'
    def decide(seq,key):
        return random.Random(str((seq,key))).choice(menu+[None])
    def first_reply(e,req,log):
        results=[]
        for s,seq,key,_ in req:
            ans=decide(seq,key)
            results.append(None if ans is None else (ans,None))
        return results,[None]*len(results)
    def plain(e,s):
        return [u['act']for u in s['steps']]
    def read(f):
        return ['q']
    env=locals().copy()
    exec(compile(ast.Module(body=keep,type_ignores=[]),'sample.py','exec'),env)
    paths=[dict(idx=i,source=dict(idx=i,prefix=[step('a')]*(i%13),stage=1,goal='1',q=0,menu=menu),
           route=[step(v)for v in ['b','c','d'][:i%4]+['win']])for i in range(60)]
    runs=env['release'](None,paths,range(6),None)
    nodes={(x['idx'],x['t']):x for x in env['nodes'](paths)}
    assert any(r['matched']for r in runs)and any(r['stop']for r in runs)
    for r in runs:
        i=r['idx'];j=r['t']
        actions=[s['act']for s in nodes[i,j]['prefix']]
        failed=False
        while len(actions)<16 and (not actions or actions[-1]!='win'):
            k=303000000+i*10000+r['rep']*1000+len(actions)*4
            a=decide(actions,k)
            if a is None:
                failed=True;break
            actions.append(a)
        assert r['stop']==int(failed) and r['final']==credit('1',actions)
    print('checked',len(runs),'coupled',sum(x['matched']for x in runs))

if __name__=='__main__':check()
