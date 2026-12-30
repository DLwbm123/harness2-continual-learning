"""Matched no-hint and short old-task prefixes, with no terminal supervision."""
from io328 import *
import devices
import random,re
from collections import defaultdict
from core import credit
from engine import Actor,add,SamplingParams,pick
from roll import make,render,send
from search import offer
from advice import _GOAL

ARMS='TBHFU'

def setup(e,block,ordinary):
    train=read('train.json')
    specs=[(q,k,r) for q in range(len(train)) for k in ('N' if ordinary else ARMS)
           for r in (range(8) if ordinary else (6,7))]
    items=[dict(q=q,id=train[q],rep=r) for q,k,r in specs]
    states=make(e,items)
    for s,(q,k,r) in zip(states,specs,strict=True):
        g=_GOAL.fullmatch(s['goal'].lower())
        assert g and s['q']==q and s['rep']==r
        old=read('form.json').format(g[1],g[2])
        s.update(block=block,arm=k,old=old,word=g[1],destination=g[2],words=set(re.findall(r'[a-z0-9]+',s['goal'].lower())),
                 cut=0 if k=='N' else None,value=0.,held=None,taken=set(),changed=set(),placed=set(),evidence=[],
                 vals=[0.],score=0.,fallback=0,tokens=0,tries=0,offers=0,followed=0)
    return states

def ask(e,s,weights,t,seed):
    teaching=s['cut'] is None
    goal=s['old'] if teaching else s['goal']
    obs=s['obs']
    if t==0 and teaching:
        obs=[obs[0].rsplit('Your task is to:',1)[0]+'Your task is to: '+goal]
    p=render(e.spec,obs,[z['act'] for z in s['steps']],goal,s['menu'])
    suggestion=''
    if teaching and s['arm'] in 'HFU':
        suggestion=offer(s,None if s['arm']=='U' else weights,seed+3)[0]
        if suggestion:
            assert suggestion in s['menu']
            s['offers']+=1
            p=add(p,f"One possible next step is '{suggestion}'. Check whether it fits the current situation.")
    return p,('base' if s['arm'] in 'BF' else 'a') if teaching else 'r3',suggestion

def play(e,block,ordinary,weights):
    ss=setup(e,block,ordinary)
    for t in range(16):
        live=[i for i,s in enumerate(ss) if not s['end']]
        if not live:break
        prompts={};seeds={};using={};hints={}
        for i in live:
            s=ss[i]
            assert len(s['steps'])==t
            seeds[i]=34200000+block*100000+s['q']*10000+s['rep']*100+t*4
            prompts[i],using[i],hints[i]=ask(e,s,weights,t,seeds[i])
        acts=[None]*len(ss)
        for attempt in range(2):
            calls=defaultdict(list)
            for i in live:
                if acts[i] is None:calls[using[i]].append(i)
            for net,ix in calls.items():
                cfg=[SamplingParams(temperature=.85,max_tokens=640,seed=seeds[i]+attempt,top_p=1.,top_k=-1) for i in ix]
                ans=e.generate([prompts[i] for i in ix],cfg,net)
                for i,r in zip(ix,ans,strict=True):
                    a=r.outputs[0]
                    ss[i]['tries']+=1
                    ss[i]['tokens']+=len(a.token_ids)
                    acts[i]=pick(a.text,ss[i]['menu'])[0]
        valid={}
        for i in live:
            s=ss[i]
            valid[i]=bool(acts[i])
            if not valid[i]:
                acts[i]=random.Random(seeds[i]+2).choice(s['menu'])
                s['fallback']+=1
            elif hints[i]==acts[i]:s['followed']+=1
            v=s['value']
            credit(s,acts[i])
            if valid[i]:s['score']+=s['value']-v
            s['vals'].append(s['score'])
            if s['cut'] is None and (s['placed'] or t==7):s['cut']=t+1
        send(e,ss,acts)
        for i in live:
            s=ss[i]
            s['steps'][-1].update(valid=valid[i],net=using[i],offered=bool(hints[i]))
        if t==0 or t%4==3:log('turn',block,int(ordinary),t+1,len(live),sum(s['tokens'] for s in ss))
    rows=[]
    for s in ss:
        if s['cut'] is None:s['cut']=len(s['steps'])
        assert len(s['vals'])==len(s['steps'])+1
        assert all((a['net']=='r3')==(i>=s['cut']) for i,a in enumerate(s['steps']))
        rows.append({k:s[k] for k in ('block','q','rep','arm','word','destination','goal','cut','vals',
                                          'steps','fallback','tokens','tries','offers','followed')})
    return rows

def main():
    e=Actor()
    w=read('utility.json')
    try:
        for b in range(2):
            items=[]
            for ordinary in [True,False]:
                p=out(str(b)+('normal' if ordinary else 'alternate'))
                if not p.is_file():save(p,play(e,b,ordinary,w))
                items+=read(p)
            assert len(items)==162
            save(out(str(b)+'all'),items)
            log('block',b,len(items))
    finally:e.sim.close()

if __name__=='__main__':main()
