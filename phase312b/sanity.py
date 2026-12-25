"""Check execution boundaries with invented, deterministic mini-episodes."""
from pathlib import Path
import json
import os
os.environ.setdefault('SLOT','5')
from measure import KEYS,play,describe
from template import pick,render,REVISION

class Demo:
    def send(self,op,data,audit=False):
        if op=='start':
            assert len(data)==2 and audit
            self.t=0
            return [['Kitchen.\nYour task is to: put a clean cup in sinkbasin.', ['look', 'take cup 1 from shelf 2']] for _ in data]
        self.t+=1
        if self.t==1:return [[['Ready.',['clean cup 1 with sinkbasin 1']],None] for _ in data]
        if self.t==2:return [[['Washed.',['move cup 1 to sinkbasin 1']],None] for _ in data]
        if self.t==3:return [[None,True],[['No change.',['look']],None]]
        assert data==[None,'look']
        return [None,[['No change.',['look']],None]]

def check():
    def act(states,mode,t):
        assert all(not s['done'] and not s['win'] and 'value' not in s for s in states)
        return [next((k for k in s['menu'] if k.startswith('take')),s['menu'][0]) for s in states]
    a,b=play(Demo(),'O',act,[(None,'a'),(None,'b')],0)
    assert a['phase']=='success' and b['phase']=='full_without_success'
    sa,sb=(dict(zip(KEYS,row['metrics'],strict=True)) for row in (a,b))
    assert sa['steps']==3 and sb['steps']==50 and sa['rule1000']==sb['rule1000']==1000
    assert sb['repeat']==46 and sa['offered_change']==sa['offered_final']==1
    scene=dict(goal='put a clean cup in sinkbasin.',menus=[('take cup 1 from shelf 2',),('look','clean cup 1 with sinkbasin 1')],
               actions=['take cup 1 from shelf 2','look'],win=0,stats={})
    assert describe(scene,'a')['phase']=='missed_transform'
    scene['menus'][1]=('look',)
    assert describe(scene,'a')['phase']=='no_transform_option'
    menu=['go to cabinet 1','go to cabinet 10']
    assert pick('Action: go to cabinet 10',menu)==(menu[1],True)
    assert pick('invalid',menu)==(None,False)
    assert pick('Action: look\nAction: go to cabinet 1',menu)==(menu[0],False)
    cfg=json.loads(Path('template.json').read_text())
    assert cfg['revision']==REVISION
    a=render(cfg,['opening-unique'],[],'query',menu)
    b=render(cfg,['opening-unique','event-unique'],['act-unique'],'query',menu)
    assert 'opening-unique' in a and 'opening-unique' not in b
    assert b.count('event-unique')==2 and b.count('act-unique')==1
    assert a.endswith('</think>\n\n') and b.endswith('</think>\n\n')
    print('synthetic actions, termination, progress, priority, template: ok')

if __name__=='__main__':check()
