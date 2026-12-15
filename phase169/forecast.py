"""Score the effect of a write in a simulated future, and discard all simulation parameters."""
import time
import torch
import numpy as np
from torch.nn import functional as F
from runner import m,tr,est
from bounded import mix
from absolute import compute,loader
from imprint import ordinary
from content import branch,models
from continuation import main

ARMS=list('OPFZKHRSTANC')
SIMULATION=[0.,0]


def choose(evidence):
    return int(np.argmax(np.where(evidence[:,0]>=-1.e-10,evidence[:,1],-np.inf)))


@torch.no_grad()
def measure(cache,arms,c,probes,context):
    weights=m.cat([tr.project(tr.row(arm,c),c) for arm in arms])
    keep=[]
    transfer=[]
    for idx,obj in probes:
        z=est.score(cache,weights,idx)
        keep.append(-obj.evaluate(z)[:,0])
        code=cache.rr[idx[0],5]
        check=context[code][1]
        sign=torch.as_tensor(cache.rr[check,5],device=z.device)*2.-1.
        value=est.score(cache,weights,check)
        transfer.append(F.logsigmoid(value*sign).mean(1))
    scores=torch.stack([torch.stack(keep).mean(0),torch.stack(transfer).mean(0)],1)
    assert torch.isfinite(scores).all()
    return (scores-scores[0:1]).cpu().numpy()


def virtual(cache,arms,c,probes,context,replay,original):
    if torch.equal(arms[0][0],arms[1][0]) and all(torch.equal(x,y) for m0 in arms[1:] for x,y in zip(arms[0],m0)):
        return np.zeros((3,len(arms),2))
    evidence=[measure(cache,arms,c,probes,context)]
    torch.cuda.synchronize()
    begin=time.time()
    for start in (0,2):
        clones=arms
        for plan,target in replay[start:start+2]:
            clones=[ordinary(cache,s,plan,target,original) for s in clones]
            SIMULATION[1]+=len(arms)*3
        evidence.append(measure(cache,clones,c,probes,context))
    torch.cuda.synchronize()
    SIMULATION[0]+=time.time()-begin
    return np.stack(evidence)


def factor(cache,paths,states,probes,pair,context,replay,original):
    p,f,z,_,k,h,_,_=models(paths)
    code=cache.rr[probes[-1][0][0],5]
    c=states[-1][-1]
    assert code==cache.rr[pair[0][0],1]
    with torch.no_grad():
        beta=compute(cache,states,probes,context[code][0])[0,0]
        r,d=mix(p,f,c,torch.as_tensor(beta,device=c.device))
    arms=[p,f,z,k,h,r]
    data=virtual(cache,arms,c,probes,context,replay,original)
    future=choose(data[1:].mean(0))
    current=choose(data[0])
    policy=np.array([future,current])
    return arms+[arms[future],arms[current]],[d],dict(prediction=data,policy=policy,beta=beta)


factor.uses_replay=True


def study(job):
    main(job=job,arms=ARMS,reference=7,factor=factor,threshold=True,starter=branch,loader=loader)
    print('simulation_seconds_steps',round(SIMULATION[0],3),SIMULATION[1],flush=True)


if __name__=='__main__':
    study(192)
