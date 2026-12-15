"""Estimate expert contributions to both sides of a synthetic cross-turn decision."""
from runner import est,extend,m,tr
from bounded import estimate,mix
from continuation import main
import numpy as np
import torch
import torch.nn.functional as F

ARMS=list('OPFBRTEXJANC')


def loader(cache):
    idx,_=extend(cache,186,'reference')
    rows=cache.rr[idx]
    groups={}
    for code in np.unique(rows[:,1]):
        parts=[idx[(rows[:,1]==code)&(rows[:,3]==u)] for u in (0,1)]
        for x in parts:
            assert np.array_equal(cache.rr[x,5].reshape(-1,2),np.tile([1,0],(len(x)//2,1)))
        groups[code]=parts
    return groups


def moment(cache,state,idx):
    z,g=est.view(cache,state,idx)
    y=torch.as_tensor(cache.rr[idx,5],device=z.device,dtype=torch.float64)
    p=z.sigmoid()
    return est.moments(g,(y-p)/len(y),p*(1-p)/len(y))


def compute(cache,states,probes,train):
    keep=est.retention(cache,states[-1],probes[:5])
    parts=[moment(cache,s,train) for s in states]
    return np.stack([est.optimize(est.average(v),keep)[0] for v in (parts,parts[-1:])])


def audit(cache,models,axis,held):
    writes=m.cat([tr.project(tr.row(s,axis),axis) for s in models])
    z=est.score(cache,writes,held)
    h=torch.as_tensor(cache.rr[held,5],device=z.device).bool()
    signed=(2*h.double()-1.)*z
    decisions=(z>0)==h
    return torch.stack([F.logsigmoid(signed).mean(1),decisions[:,h].double().mean(1),
                        decisions[:,~h].double().mean(1),decisions[:,::2].logical_and(
                            decisions[:,1::2]).double().mean(1)],1).cpu().numpy()


@torch.no_grad()
def factor(cache,paths,states,probes,pair,context):
    p,f=paths[0],paths[max(paths)]
    _,v,_,c=states[-1]
    b=estimate(cache,states,probes,pair)[0,0]
    r,t=compute(cache,states,probes,context[0])[:,0]
    e=compute(cache,states,probes,pair[0])[0,0]
    x=r[np.random.default_rng(183444).permutation(8)]
    j=np.full_like(r,r.mean())
    beta=np.stack([b,r,t,e,x,j])
    packs=[mix(p,f,c,k) for k in torch.as_tensor(beta,device=c.device)]
    models=[p,f,*[q[0] for q in packs]]
    hold=audit(cache,models,c,context[1])
    stats=torch.stack([q[1] for q in packs])
    return models,[stats[1]],dict(weights6=beta,changes=stats.cpu().numpy(),hold=hold)


if __name__=='__main__':
    main(job=186,arms=ARMS,reference=4,factor=factor,threshold=True,loader=loader)
