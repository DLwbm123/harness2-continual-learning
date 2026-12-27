"""Small CPU-only integration test with controllable branch outcomes and no real items."""
import contextlib
import io
import json
from types import SimpleNamespace as Box
from unittest.mock import patch
from pathlib import Path
import sample
from common import N,LIMIT
from rules import Repeats,empty,learn,switches
from online import Review
from measure import play

MOVE='go to room 4'
TAKE='take apple 1 from box 1'
PUT='move apple 1 to table 1'
START='Your task is to: put apple on table.'
MENU=[MOVE,TAKE]

class World:
    def send(self,op,items,audit=False):
        if op=='start':
            assert audit==getattr(self,'audit',False)
            self.audit=audit
            self.step=0
            return [[START,list(MENU)] for _ in items]
        self.step+=1
        return [None if x is None else
                [None,True if self.audit else None] if x==PUT or self.step==5 else
                [['same' if x==MOVE else 'held',list(MENU if x==MOVE else [MOVE,PUT])],None]
                for x in items]

class Actor:
    def draw(self,states,family,t,live,notes=None):
        cmd,rows=[None]*N,[None]*N
        for i in live:
            s=states[i]
            if notes:
                assert t==1 and notes[i]==MOVE
                x=(None,MOVE,TAKE,TAKE)[i%4]
            elif PUT in s['menu']:
                x=PUT
            elif i%4==2 and t==2:
                x=None
            else:x=MOVE
            cmd[i]=x
            if x is not None:rows[i]=dict(raw=[-1.],test=x,advice=bool(notes))
        return cmd,rows,dict(tries=len(live),tokens=len(live))

def paired():
    prior=empty()
    negative=learn(prior,[dict(scene=0,context='immediate',delta=-.5)])
    assert prior==empty() and not any(switches(negative,False).values())
    with patch.object(sample,'get_scenes',return_value=['x']*N),contextlib.redirect_stdout(io.StringIO()):
        for fixed in [False,True]:
            rows,stats,rule,events=sample.run(Actor(),World(),0,negative,fixed)
            assert len(events)==8 and events[0]['valid']==False
            assert events[1]['valid'] and not events[1]['changed'] and events[1]['delta']==0.
            assert events[2]['censored'] and events[2]['steps']==1 and events[2]['delta']==.5
            assert events[3]['delta']==.95 and events[3]['steps']==4
            assert all(e['used']==fixed and e['context']=='immediate' for e in events)
            assert sum(r['advice'] for r in rows)==4*int(fixed)
            assert sum(r['test']==PUT and r['i']%4==3 for r in rows)==2*int(fixed)
            assert stats['simulator_steps']>stats['decisions']
            assert rule['before']==negative and switches(rule['after'],False)['immediate']
    t=Repeats()
    t.record(MENU,MOVE,0.,False)
    t.record(['go to room 2'],'go to room 2',0.,False)
    assert t.offer(MENU,MOVE,2,LIMIT)=='return'
    assert t.offer(MENU,MOVE,3,LIMIT) is None
    for external,gain in [(True,0.),(False,.5)]:
        t=Repeats()
        t.record(MENU,MOVE,0.,False)
        t.record(MENU,MOVE,gain,external)
        assert t.offer(MENU,MOVE,3,LIMIT) is None

class Base:
    def __init__(self):
        self.spec=json.loads(Path('template.json').read_text())
        self.llm=self
        self.params,self.request=None,None
    def __call__(self,states,mode,t):
        return [PUT if PUT in s['menu'] else MOVE for s in states]
    def generate(self,prompts,*a,**kw):
        assert all('initial proposal' in p and MOVE in p for p in prompts)
        return [Box(prompt_token_ids=[1],outputs=[Box(token_ids=[2],text='Action: '+TAKE)]) for p in prompts]

def deployment():
    import os
    with patch.dict(os.environ,STREAM='3128800'):
        for on in (False,True):
            agent=Review(Base(),dict(immediate=on))
            w=World()
            w.audit=True
            rows=play(w,'G',agent,[('x','x'),('y','y')],0)
            assert agent.stats['changed']==int(on)*2
            assert all(r['metrics'][1]==(3 if on else 5) for r in rows)
    print('paired selection, delayed utility, censoring, common prefixes and deployment OK')

if __name__=='__main__':
    paired()
    deployment()
