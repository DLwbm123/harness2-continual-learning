"""One public transition per distinct proposal. Save no text or executable actions."""
from pathlib import Path
import json
import os
import time
from core import Simulator
from template import render
from observations import novelty
from select_action import load,nominate,apply,opportunity,ARMS

OUT=Path('output')
BATCH=4

def save(name,data):
    p=OUT/name
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
    tmp.replace(p)

def one(c,cmd,observation):
    assert cmd in c['commands']
    now=apply(c['state'],cmd)
    assert now['value']==c['state']['value']
    if observation is None:return (0,0,1)
    menu=observation[1]
    return (int(opportunity(now,menu)),int(novelty(menu,c['seen'],now['words'])['goal_word']),0)

def replay(sim,spec,cases):
    # Duplicate a game only if the proposed actions are different.
    unique=[list(dict.fromkeys(x['commands'])) for x in cases]
    work=[(i,cmd) for i,opts in enumerate(unique) for cmd in opts]
    values=[{} for _ in cases]
    obs=sim.send('start',[cases[i]['source'] for i,cmd in work],audit=False)
    assert len(obs)==len(work)
    full=[[] for _ in work]
    count=0
    for t in range(max(x['turn'] for x in cases)+1):
        act=[None]*len(work)
        for h,(i,cmd) in enumerate(work):
            c=cases[i]
            if c['turn']<t:continue
            text,menu=obs[h]
            assert tuple(sorted(menu))==c['menus'][t],(i,t,'menu')
            full[h].append(text)
            if c['turn']==t:
                goal=full[h][0].rsplit('Your task is to:',1)[1].strip()
                expected=render(spec,full[h],list(c['history']),goal,sorted(menu))
                assert expected==c['prompt'],(i,t,'prefix')
                act[h]=cmd
            else:act[h]=c['history'][t]
            assert act[h] in menu
            count+=1
        answers=sim.send('step',act,audit=False)
        for h,(i,cmd) in enumerate(work):
            if act[h] is None:continue
            next_obs,flag=answers[h]
            assert flag is None
            if cases[i]['turn']==t:
                values[i][cmd]=one(cases[i],cmd,next_obs)
            else:
                assert next_obs is not None
                obs[h]=next_obs
    records=[]
    for c,order,bucket in zip(cases,unique,values,strict=True):
        assert sorted(order)==sorted(bucket)
        result=[bucket[cmd] for cmd in c['commands']]
        assert len(result)==len(ARMS)
        records.append(dict(stage=c['stage'],scene=c['scene'],turn=c['turn'],
                            groups=[order.index(a) for a in c['commands']],
                            opportunity=[y[0] for y in result],goal=[y[1] for y in result],
                            ended=[y[2] for y in result]))
    return dict(records=records,steps=count,branches=len(work))

def main():
    from tokenizers import Tokenizer
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    tok=Tokenizer.from_file('model/tokenizer.json')
    cases=nominate(tok)
    spec=load(Path('template.json'))
    config=dict(arms=ARMS,batch=BATCH,n=len(cases),starts=list(range(0,len(cases),BATCH)))
    save('fixed.json',config)
    print('ready',len(cases),len(config['starts']),flush=True)
    sim=Simulator()
    try:
        for start in config['starts']:
            name=f'part{start}.json'
            batch=cases[start:start+BATCH]
            if (OUT/name).exists():
                assert len(load(OUT/name)['records'])==len(batch)
                continue
            data=replay(sim,spec,batch)
            save(name,data)
            if start%32==0:print('processed',start+len(batch),flush=True)
    finally:sim.close()
    save('done.json',dict(at=time.time()))
    print('complete',flush=True)

if __name__=='__main__':main()
