"""Shared sealed evaluation with a common greedy executor. The scorer runs later."""
from io328 import *
import devices
import random
from engine import main as sample_training
from actor import Actor,make,send,render,decide
from engine import add,SamplingParams,pick
from duration import advance
from search import offer

def play(e,items,arm,net,f):
    states=make(e,items)
    costs=[0,0]
    actions=[0,0]
    custom=arm in ('U','C','R','P','J')
    timing=read('timer.json') if arm in ('C','R','J') else None
    weights=read('utility.json') if arm in ('J','P') else None
    for s in states:s.update(fallback=0,offered=0,chosen=0,projected=0)
    for t in range(50):
        ids=[i for i,s in enumerate(states) if not s['end']]
        if not ids:break
        drafts=decide(e,states,ids,'L' if timing else 'U',costs) if custom else ['']*len(ids)
        prompts={};seeds={};hints={}
        for i,draft in zip(ids,drafts,strict=True):
            s=states[i]
            seed=3284100+f*10000+s['q']*1000+t*3
            seeds[i]=seed
            target=advance(s,draft,timing) if timing else draft
            s['projected']+=int(bool(target))
            plain=render(e.spec,s['obs'],[z['act'] for z in s['steps']],target or s['goal'],s['menu'])
            hint=offer(s,weights,11840000+f*100000+s['q']*10000+t*4+3)[0] if arm in ('R','P','J') else ''
            if hint:
                assert hint in s['menu']
                plain=add(plain,f"One possible next step is '{hint}'. Check whether it fits the current situation.")
                s['offered']+=1
            hints[i]=hint
            prompts[i]=plain
        acts=[None]*len(states)
        for attempt in range(2):
            pending=[i for i in ids if acts[i] is None]
            if not pending:break
            params=[SamplingParams(temperature=0.,max_tokens=640,top_p=1.,top_k=-1,seed=seeds[i]+attempt) for i in pending]
            results=e.generate([prompts[i] for i in pending],params,net)
            for i,res in zip(pending,results,strict=True):
                answer=res.outputs[0]
                actions[0]+=1
                actions[1]+=len(answer.token_ids)
                cmd,_=pick(answer.text,states[i]['menu'])
                if cmd:acts[i]=cmd
        for i in ids:
            if acts[i] is None:
                states[i]['fallback']+=1
                acts[i]=random.Random(seeds[i]+2).choice(states[i]['menu'])
            elif hints[i]==acts[i]:states[i]['chosen']+=1
        send(e,states,acts)
        if (t+1)%10==0:log('turn',arm,f,t+1,len(ids),actions[1])
    episodes=[]
    for s in states:
        episodes.append(dict(f=f,q=s['q'],ended=s['end'],acts=[z['act'] for z in s['steps']],
                             menus=[z['menu'] for z in s['steps']],obs=s['obs'][:len(s['steps'])],
                             fallback=s['fallback'],offered=s['offered'],chosen=s['chosen'],projected=s['projected']))
    return dict(episodes=episodes,planner=costs,solver=actions)

def evaluate():
    paths=read('sealed')['paths']
    e=Actor()
    try:
        for arm,net in paths.items():
            if net!=arm and net in ('r3','k3') and arm in ('N','K'):
                # If an E update did not change the adapter, reuse the old A batch.
                assert paths[net]==net
            for f in ([0] if arm in ('a','r3','k3') else [0,4]):
                targets=sim_targets('test',[f])
                for j in range(0,len(targets),8):
                    key=out('eval_'+arm+'_'+str(f)+'_'+str(j))
                    if key.exists():continue
                    if f==0 and net in ('r3','k3') and arm in ('N','K'):
                        save(key,read(out('eval_'+net+'_0_0')))
                        continue
                    items=[dict(q=q,id=x,rep=0) for _,q,x in targets[j:j+8]]
                    save(key,play(e,items,arm,net,f))
                    log('completed batch',arm,f,j,len(items))
    finally:e.sim.close()

if __name__=='__main__':
    if Path('sealed').exists():evaluate()
    else:sample_training()
