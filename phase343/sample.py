"""Four common random continuations per state and candidate. No online value feedback."""
from io328 import *
import devices
from collections import defaultdict
from engine import Actor,SamplingParams,pick,segment
from roll import make,send,render
from panel import batches
from measure import progress

def replay(e,states,arm):
    form=read('form.json')
    ids=read('train.json')
    plans=[(s,r) for s in states for r in range(4)]
    ss=make(e,[dict(q=z['q'],rep=r,id=ids[z['q']]) for z,r in plans])
    for s,(z,r) in zip(ss,plans,strict=True):
        assert s['goal']==z['goal'] and s['rep']==r
        s.update(key=z['key'],arm=arm,word=z['word'],dst=z['dst'],old=form.format(z['word'],z['dst']),
                 prefix=len(z['prefix']),tokens=0,calls=0,cut=None)
    for t in range(max(s['prefix'] for s in ss)):
        actions=[]
        for s,(z,_) in zip(ss,plans,strict=True):
            if t>=s['prefix']:
                actions.append(None)
                continue
            a=z['prefix'][t]
            assert not s['end'] and a['menu']==s['menu'] and a['valid']
            actions.append(a['act'])
        send(e,ss,actions)
    for s,(z,_) in zip(ss,plans,strict=True):
        assert not s['end'] and s['steps']==z['prefix']
        assert len(s['obs'])==len(s['steps'])+1
    return ss

def request(e,s):
    use=s['cut'] is None
    goal=s['old'] if use and s['arm'] in 'OT' else s['goal']
    obs=s['obs']
    if not s['steps'] and goal!=s['goal']:
        obs=[obs[0].rsplit('Your task is to:',1)[0]+'Your task is to: '+goal]
    net='base' if use and s['arm'] in 'BT' else 'r3'
    return net,render(e.spec,obs,[a['act'] for a in s['steps']],goal,s['menu'])

def play(e,states,arm,index):
    ss=replay(e,states,arm)
    for t in range(12):
        live=[i for i,s in enumerate(ss) if not s['end'] and not s['invalid']]
        if not live:break
        assert all(len(ss[i]['steps'])-ss[i]['prefix']==t for i in live)
        req={i:request(e,ss[i]) for i in live}
        acts=[None]*len(ss)
        accepted={}
        for attempt in range(2):
            todo=defaultdict(list)
            for i in live:
                if acts[i] is None:todo[req[i][0]].append(i)
            for net,ix in todo.items():
                opts=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,
                     seed=134300000+ss[i]['key']*10000+ss[i]['rep']*100+t*3+attempt) for i in ix]
                results=e.generate([req[i][1] for i in ix],opts,net)
                for i,a in zip(ix,results,strict=True):
                    ans=a.outputs[0]
                    ss[i]['calls']+=1
                    ss[i]['tokens']+=len(ans.token_ids)
                    acts[i]=pick(ans.text,ss[i]['menu'])[0]
                    if acts[i]:
                        accepted[i]=(segment(e.tok,ans,acts[i]),attempt)
        for i in live:
            if not acts[i]:
                ss[i]['invalid']=True
                acts[i]=None
        send(e,ss,acts)
        for i in live:
            s=ss[i]
            if s['invalid']:continue
            # The already generated reply is retained only for a possible later training pass.
            # Neither the selector nor the score computation reads these token IDs.
            y,attempt=accepted[i]
            s['steps'][-1].update(net=req[i][0],y=y,attempt=attempt)
            if s['cut'] is None and (t==3 or progress(s['steps'],s['word'],s['dst'])['placed_now']):
                s['cut']=t+1
        if t in (0,3,7,11):log('turn',index,arm,t+1,len(live),sum(s['tokens'] for s in ss))
    rows=[]
    for s in ss:
        tail=s['steps'][s['prefix']:]
        if s['cut'] is None:s['cut']=len(tail)
        assert 0<=s['cut']<=min(len(tail),4)
        assert s['invalid'] or s['end'] or len(tail)==12
        assert all((z['net']=='base')==(s['arm'] in 'BT' and i<s['cut']) for i,z in enumerate(tail))
        rows.append(dict(key=s['key'],rep=s['rep'],arm=s['arm'],cut=s['cut'],invalid=s['invalid'],
                         tokens=s['tokens'],calls=s['calls'],steps=tail))
    return rows

def main():
    e=Actor()
    states=read('panel.json')
    try:
        for i,subset in enumerate(batches(states)):
            for arm in 'NOBT':
                f=out(arm+str(i))
                if not f.exists():save(f,play(e,subset,arm,i))
                assert len(read(f))==4*len(subset)
                log('sampled',i,arm,4*len(subset))
    finally:e.sim.close()

if __name__=='__main__':main()
