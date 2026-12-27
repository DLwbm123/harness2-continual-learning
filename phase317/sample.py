"""Paired online paths. Only choices fixed before the first step reach actor training."""
from collections import Counter
import math
import random
import time
from common import OUT,GROUP,N,LIMIT,config,load,save,seed,stamp,tag,targets
from core import Simulator,credit,observe
from engine import Engine,get_scenes,initial
from rules import Repeats,contrast,empty,switches,verify

def decision(s,cmd,row,family,i,t):
    fallback=cmd is None
    if fallback:
        assert row is None
        cmd=random.Random(seed(family,i,t,2)).choice(sorted(s['menu']))
    assert cmd in s['menu']
    offered=any(len(w)>=3 and w[0]=='take' and w[1] in s['words']
                for w in (a.lower().split() for a in s['menu']))
    before=s['value']
    credit(s,cmd)
    gain=s['value']-before
    s['actions'].append(cmd)
    return dict(cmd=cmd,row=None if row is None else dict(row,gain=gain),gain=gain,
                fallback=fallback,offered=offered)

def advance(s,result,t):
    data,flag=result
    assert flag is None
    if data is None:
        s['stop']=True
    else:
        s['full'].append(data[0])
        observe(s,[data[0],list(data[1])],t+1)

def previous(slot,stage):
    if not stage:return empty()
    # First draw is shared. Later draws belong to the corresponding current actor.
    k=tag(slot if stage>1 else '5',stage-1)
    assert (OUT/(k+'.sample.ok')).exists()
    return load(OUT/(k+'.sample'))['rule']['after']

def run(engine,sim,family,prior,fixed):
    enabled=switches(prior,fixed)
    ids=get_scenes(family)
    obs=sim.send('start',ids+ids,audit=False)
    assert len(obs)==2*N and obs[:N]==obs[N:]
    a=[initial(o) for o in obs[:N]]
    b=[initial(o) for o in obs[N:]]
    trackers=[Repeats() for _ in a]
    forked=set()
    events={}
    lhs,rhs=[],[]
    calls={k:Counter(tokens=0,tries=0,fixed=0) for k in ['raw','reminder','suffix']}
    def generate(key,states,turn,index,notes=None):
        if not index:return [None]*N,[None]*N
        cmd,rows,log=engine.draw(states,family,turn,index,notes)
        calls[key].update(log)
        return cmd,rows
    for t in range(LIMIT):
        live=[i for i,s in enumerate(a) if not s['stop']]
        extra=[i for i in sorted(forked) if not b[i]['stop']]
        if not live and not extra:break
        raw,base=generate('raw',a,t,live)
        notes={}
        for i in live:
            ctx=trackers[i].offer(a[i]['menu'],raw[i],t,LIMIT)
            if ctx:
                assert i not in events and a[i]==b[i]
                notes[i]=raw[i]
                events[i]=dict(scene=i//GROUP,turn=t,context=ctx,used=enabled[ctx])
        other,advised=generate('reminder',b,t,list(notes),notes)
        alt,continuation=generate('suffix',b,t,extra)
        for i in notes:
            changed=other[i] is not None and other[i]!=raw[i]
            events[i].update(valid=other[i] is not None,changed=changed)
            if changed:
                forked.add(i)
                alt[i],continuation[i]=other[i],advised[i]
        left,right=[None]*N,[None]*N
        for i in live:
            step=decision(a[i],raw[i],base[i],family,i,t)
            left[i]=step
            trackers[i].record(a[i]['menu'],step['cmd'],step['gain'],step['fallback'])
        for i,s in enumerate(b):
            if s['stop']:continue
            cmd,row=(alt[i],continuation[i]) if i in forked else (raw[i],base[i])
            right[i]=decision(s,cmd,row,family,i,t)
        lhs.append(left)
        rhs.append(right)
        commands=[x['cmd'] if x else None for x in left+right]
        out=sim.send('step',commands,audit=False)
        assert len(out)==2*N
        for i in range(N):
            if i not in forked:assert out[i]==out[i+N]
            if left[i] is not None:advance(a[i],out[i],t)
            if right[i] is not None:advance(b[i],out[i+N],t)
        stamp('turn',t+1,len(live),len(extra),len(events),len(forked))
    # Choice depends only on the old table and the observed trigger, never on a return.
    use=[bool(events.get(i,{}).get('used')) for i in range(N)]
    history=[[(r if use[i] else l)[i] for i in range(N)] for l,r in zip(lhs,rhs,strict=True)]
    selected=[(b if use[i] else a)[i] for i in range(N)]
    rows=targets([[x['row'] if x else None for x in step] for step in history])
    for i,e in events.items():
        e.update(contrast(lhs,rhs,i,e['turn']))
    pairs=list(events.values())
    table=verify(pairs,prior,fixed)
    parts=[x for step in history for x in step if x is not None]
    generated=sum(x['tokens'] for x in calls.values())
    stats=dict(decisions=len(parts),fallback=sum(x['fallback'] for x in parts),
               unaligned=sum(x['row'] is None and not x['fallback'] for x in parts),
               simulator_steps=sum(x is not None for step in lhs+rhs for x in step),
               tokens=generated,calls=calls,eligible=len(rows),nonzero=sum(abs(r['adv'])>1e-7 for r in rows),
               proxy_sum=math.fsum(s['value'] for s in selected),
               proxy_full=sum(s['value']>.999 for s in selected),
               took=sum(bool(s['taken']) for s in selected),
               offered=sum(any(step[i] and step[i]['offered'] for step in history) for i in range(N)),
               active_tokens=sum(len(r['raw']) for r in rows if abs(r['adv'])>1e-7))
    assert stats['eligible']==stats['decisions']-stats['fallback']-stats['unaligned']
    assert stats['decisions']==sum(len(s['actions']) for s in selected)
    assert stats['active_tokens']<=generated and stats['took']<=stats['offered']
    return rows,stats,table,pairs

def main():
    when=time.time()
    slot,stage,family=config()
    key=tag(slot,stage)
    prior=previous(slot,stage)
    engine=Engine(slot,stage)
    sim=Simulator()
    try:
        rows,stats,table,pairs=run(engine,sim,family,prior,slot=='5')
    finally:sim.close()
    save(OUT/(key+'.rows'),rows)
    save(OUT/(key+'.sample'),dict(family=family,stage=stage,stats=stats,rule=table,
                                 events=pairs,seconds=time.time()-when))
    stamp('sampled',stage,len(pairs),stats)
if __name__=='__main__':main()
