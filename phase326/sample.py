"""One greedy prefix per problem and an alternate natural response in each eligible state."""
import os
from collections import Counter
from pathlib import Path
from common import OUT,save,load,stamp
from core import Simulator
from interface import initial,items,record,snapshot,BATCHES
from generator import Generate
from select_action import initial as blank,apply,opportunity
from template import render
from alternate import proposal
from paths import one_step

def initial_draw(sim,policy,b):
    group=items(b)
    observations=sim.send('start',[p for _,p in group],audit=False)
    states=[initial(o,uid,0) for (uid,_),o in zip(group,observations,strict=True)]
    for t in range(13):
        live=[i for i,s in enumerate(states) if not s['done'] and not s.get('cut')]
        if not live:break
        actions=policy([states[i] for i in live],'G',t)
        batch=[None]*len(states)
        for i,a in zip(live,actions,strict=True):
            s=states[i]
            if s['stats'].get('fallback',0):s['cut']=True
            else:batch[i]=a
        if not any(batch):break
        obs=sim.send('step',batch,audit=False)
        for i,a in enumerate(batch):
            if a is not None:record(states[i],a,obs[i],t)
    return [dict(snapshot(s),cut=int(bool(s.get('cut')))) for s in states]

def candidates(spec,b,rows):
    cases=[]
    for (uid,p),row in zip(items(b),rows,strict=True):
        assert uid==row['uid'] and len(row['actions'])<=13
        import re
        v=blank(set(re.findall('[a-z0-9]+',row['goal'].lower())))
        prompts=[]
        menus=[]
        for t,(a,m) in enumerate(zip(row['actions'],row['menus'],strict=True)):
            h=tuple(row['actions'][:t])
            menus.append(tuple(m))
            prompts.append(render(spec,row['full'][:t+1],list(h),row['goal'],m))
            if len(m)>=2 and not opportunity(v,m):
                cases.append(dict(state=v,history=h,prompts=tuple(prompts),menus=tuple(menus),
                                  source=p,commands=(a,),rec=dict(scene=uid,sample=t)))
            v=apply(v,a)
    return cases

def generate(sim,actor,b):
    root=OUT/f'{b}.root'
    if not root.exists():save(root,initial_draw(sim,actor,b))
    rows=load(root)
    cases=candidates(actor.spec,b,rows)
    path=OUT/f'{b}.alternates'
    if not path.exists():
        replies=[]
        for start in range(0,len(cases),8):
            replies+=proposal(actor,cases[start:start+8])
        save(path,replies)
    replies=load(path)
    cost=Counter(considered=len(cases))
    pairs=[]
    for c,r in zip(cases,replies,strict=True):
        for k in ('tokens','tries','illegal','same','unaligned'):cost[k]+=r[k]
        if r['alt'] is None:
            assert r['tries']==2 and r['reply'] is None
            continue
        z=r['reply']
        assert actor.tok.decode(z['ids'][:z['start']],skip_special_tokens=False)==c['prompts'][-1]
        assert actor.tok.decode(z['ids'][z['start']+z['first']:],skip_special_tokens=False).strip()==r['alt']
        assert r['alt']!=c['commands'][0] and r['alt'] in c['menus'][-1]
        pairs.append(dict(c,commands=(c['commands'][0],r['alt'])))
    assert cost['tries']==len(pairs)+cost['same']+cost['illegal']+cost['unaligned']
    outcomes,steps=one_step(sim,actor.spec,pairs)
    for row in rows:row.update(point=None,cases=[])
    for c,o in zip(pairs,outcomes,strict=True):
        record=c['rec']
        row=rows[record['scene']-b*8]
        assert row['uid']==record['scene']
        row['cases'].append(dict(turn=record['sample'],o=o))
        if o[0]!=o[1] and row['point'] is None:
            row['point']=dict(turn=record['sample'],original=c['commands'][0],alt=c['commands'][1],o=o)
    return dict(rows=rows,cost=dict(cost,pairs=len(pairs),steps=steps))

if __name__=='__main__':
    from vllm import SamplingParams
    slot=os.environ['SLOT']
    side='57'.index(slot)
    actor=Generate()
    actor.make=SamplingParams
    actor.tok=actor.llm.get_tokenizer()
    actor.current=actor.request
    sim=Simulator()
    try:
        for b in range(side,BATCHES,2):
            path=OUT/f'{b}.plan'
            if not path.exists():save(path,generate(sim,actor,b))
            z=load(path)
            assert [v['uid'] for v in z['rows']]==[uid for uid,_ in items(b)]
            stamp('locked',b,z['cost']['pairs'],sum(r['point'] is not None for r in z['rows']))
    finally:sim.close()
