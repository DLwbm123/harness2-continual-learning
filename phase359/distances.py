"""Descriptive parameter distances for BF16 LoRA checkpoints, not a measure of task ability."""
from pathlib import Path
from math import sqrt
import json
from initial import compare, read_net

def loaded(n,k):
    prefix = Path('..')/('trial'+str(n))/'output'/('entry'+k)
    cfg = json.loads((prefix/'adapter_config.json').read_text())
    assert cfg['lora_alpha']/cfg['r']==2
    return read_net(k, prefix.parent)

def distances(limit=12):
    n4 = loaded(352,'n4')
    y = loaded(352,'Y')
    low = loaded(353,'Y96')
    g4 = loaded(351,'G4')
    h = dict(high=compare(y,n4), low=compare(low,n4), continued=compare(g4,y))
    last = {}
    for k in ('R','B','S','P'):
        prev=g4
        dist=[]
        steps=[]
        for n in range(1,limit+1):
            who = k if n==12 else k+str(n)
            w = loaded(359,who)
            dist.append(compare(w,g4))
            steps.append(compare(w,prev))
            prev=w
        h[k]=dict(from_start=dist, steps=steps, total=sum(steps), factor=dist[-1]/dist[0])
        last[k]=prev
    h['between']={}
    for k in ('R','B','S'):
        a,b = h['P']['from_start'][-1],h[k]['from_start'][-1]
        v=compare(last['P'],last[k])
        h['between'][k]=[v,(a*a+b*b-v*v)/(2*a*b)]
    return h

if __name__=='__main__':print(json.dumps(distances()))
