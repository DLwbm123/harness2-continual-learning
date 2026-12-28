"""A model-free, single-step teaching trial. Hold out the current family until the next stage."""
from collections import Counter
from pathlib import Path
from random import Random
import os,re,time
from functools import lru_cache
from copy import deepcopy
from tokenizers import Tokenizer
from common import OUT,config,tag,load,save,stamp
from effects import Effects,Calibration,select,harvest
from select_action import initial,apply,opportunity
from decide import nominate,actions
from paths import one_step
from bridge import Simulator
from rules import decision,summarize,draw

class Memory:
    def __init__(self):
        self.fixed=None
        self.bank=Effects()
        self.cal=Calibration()
        self.stage=0

    def update(self,rows,sources,records,tok):
        assert len(sources)==2
        for r in records:
            assert r['stage']==self.stage and r['role']=='A'
            for x in 'SK':
                a=r['policy'][x]
                if not a:continue
                d=r['o'][a]-r['o'][0]
                self.cal.tally[x,tuple(r['cell_key'])][r['room']].append(d-r['margin'][x])
        self.bank.add(harvest(rows,sources,tok))
        if not self.stage:self.fixed=deepcopy(self.bank)
        self.stage+=1

    def choose(self,menu,history,state,original,seed):
        assert self.stage and original in menu
        pool=sorted(menu)
        Random(seed).shuffle(pool)
        group=(original.split()[0],int(state['held'] is not None))
        cell=2*group[1]+int(original in history)
        q={'S':self.fixed.scores(state,history,pool),'K':self.bank.scores(state,history,pool)}
        commands={'U':original,**{x:select(q[x],original,pool) for x in 'SK'}}
        unique=tuple(dict.fromkeys(commands.values()))
        p={k:unique.index(a) for k,a in commands.items()}
        margins={x:q[x][commands[x]]-q[x][original] for x in 'SK'}
        signs={}
        for x,m in margins.items():
            v=self.cal.adjusted(x,group,m)
            signs[x]=int(v>1.e-12)-int(v< -1.e-12)
        if self.stage==1:assert p['K']==p['S'] and signs['K']==signs['S']
        meta=dict(verdict=signs,cell_key=list(group),margin=margins)
        return unique,p,cell,meta,0

def past(arm,j,tok):
    train=load(Path('train.json'))
    mem=Memory()
    for prev in range(j):
        k=f'{arm if prev else "0"}.{prev}'
        assert (OUT/(k+'.update.ok')).exists()
        rows=load(OUT/(k+'.rows'))
        log=load(OUT/(k+'.review'))
        assert log['stage']==prev
        mem.update(rows,train[prev],log['feedback'],tok)
    assert mem.stage==j
    return mem

def candidates(mem,rows,sources,tok,j):
    if not j:return []
    pool=nominate(mem,rows,sources,tok,'A',j,0)
    for c in pool:
        r=c['rec']
        z=r.pop('verdict')
        r.update(z)
        r['room']=int(c['source'].split('/')[0].split('-')[-1])
    return pool

def package(c,r,out,tok):
    assert out['reason']=='taught' and out['d']!=0
    a,b=(out['proposed'],0) if out['d']>0 else (0,out['proposed'])
    assert r['o'][a]==1 and r['o'][b]==0
    prefix=c['prompts'][-1]+'Action:'
    ids=tok.encode(prefix,add_special_tokens=False).ids
    rows=[]
    for act in (a,b):
        cmd=c['commands'][act]
        assert cmd in c['menus'][-1]
        full=prefix+' '+cmd
        part=tok.encode(full,add_special_tokens=False).ids
        assert part[:len(ids)]==ids and len(ids)<len(part)<=6144
        assert tok.decode(part,skip_special_tokens=False)==full
        tail=part[len(ids):]
        assert len(tail)<=48
        rows.append(tail)
    assert rows[0]!=rows[1]
    return dict(scene=r['scene'],idx=r['idx'],prefix=ids,cmd=rows)

def run():
    when=time.time()
    slot,j,family=config()
    arm=os.environ['ARM']
    assert j==family and (j or arm=='0')
    key=tag(slot,j)
    tok=Tokenizer.from_file('model/tokenizer.json')
    mem=past(arm,j,tok)
    sources=load(Path('train.json'))[j]
    raw=load(OUT/(key+'.rows'))
    pool=candidates(mem,raw,sources,tok,j)
    chosen=draw([c['rec'] for c in pool],j)
    items=[pool[i] for i in chosen]
    locked=[dict(c['rec'],commands=list(c['commands'])) for c in pool]
    lock=OUT/(key+'.prior')
    if lock.exists():assert load(lock)==dict(records=locked,draw=chosen)
    else:save(lock,dict(records=locked,draw=chosen))
    steps=0
    feedback=[]
    if items:
        sim=Simulator()
        try:o,steps=one_step(sim,load(Path('template.json')),items)
        finally:sim.close()
        feedback=actions(items,o)
    packages=[]
    for c,r in zip(items,feedback,strict=True):
        decision_info=decision(arm,r)
        if decision_info['reason']=='taught':
            packages.append(package(c,r,decision_info,tok))
    z=summarize(arm,feedback)
    assert len(packages)==z.get('taught',0)
    assert j or not feedback
    save(OUT/(key+'.pairs'),packages)
    save(OUT/(key+'.review'),dict(stage=j,feedback=feedback,steps=steps,candidates=len(pool),stats=z,
                                   seconds=time.time()-when))
    stamp('reviewed',j,len(pool),steps,z)

@lru_cache(maxsize=1)
def final_table():
    assert all((OUT/(a+'.trained')).is_file() for a in '0123')
    return past('1',6,Tokenizer.from_file('model/tokenizer.json'))

def exposure(goal,menus,actions,uid):
    """Post-label the base path after rollout. No native score or model outcome enters the function."""
    table=final_table()
    s=initial(set(re.findall('[a-z0-9]+',goal.lower())))
    history=[]
    for t,(menu,u) in enumerate(zip(menus,actions,strict=True)):
        if t>=13:break
        if len(menu)>=2 and not opportunity(s,menu):
            _,p,_,meta,_=table.choose(menu,tuple(history),s,u,3239000+int(uid)*16+t)
            if p['K']!=0 and meta['verdict']['K']>0:return 1
        history.append(u)
        s=apply(s,u)
    return 0

if __name__=='__main__':run()
