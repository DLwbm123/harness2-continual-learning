"""Frozen endpoint projection and counterfactual timing, without reference labels."""
import sys
import numpy as np
from pathlib import Path
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,m,prior,margins,setup,done,write_group,probe_metrics

def pack(x):
    return np.packbits(x,axis=-1,bitorder='little')


@torch.no_grad()
def project(cache,c,plans,idx):
    ids,a,b=m.load(ROOT/'trial151'/f'endpoint{c}.pt')
    chosen=cache.choose(plans[cache.order[0,0]][0][0])
    assert np.array_equal(chosen,ids.cpu().numpy())
    h=cache.norm.double()*(cache.head[0].double()-cache.head[1].double())
    shape=a.shape[:2]
    a1=torch.einsum('h,behr,beri->bei',h,b.double(),a.double()).unsqueeze(2)
    b1=(h/h.square().sum()).view(1,1,-1,1).expand(*shape,-1,1).contiguous()
    z4=margins(cache,(a,b),idx)
    z1=margins(cache,(a1.float(),b1.float()),idx)
    out=[]; err=0.
    for s in range(0,len(idx),256):
        x,main,skip=cache.batch(idx[s:s+256])
        def ideal(aa,bb):
            low=torch.einsum('eni,beri->bner',x.double(),aa.double())
            changes=torch.bmm(low.flatten(2),bb.double().transpose(2,3).flatten(1,2))
            y=main.double()+skip.double()+changes
            return y@h
        p=ideal(a,b);q=ideal(a1,b1)
        err=max(err,float((p-q).abs().max()))
        out.append(((p>0)!=(q>0)).sum(1).cpu().numpy())
    assert np.isfinite(err) and err<1.e-6
    return dict(native=np.stack([z4,z1]),ideal_mismatch=np.sum(out,axis=0),err=err)


def take_grid(selection):
    x=np.full((18,m.E),-1,dtype=int)
    for k in range(16):
        x[k+1,k//2]=k%2
    x[-1]=selection
    return x


def apply_raw(state,dirs,take):
    a,b=state
    n=len(take)
    u,s,v,_=dirs
    e=np.arange(m.E)[None,:]
    k=np.maximum(take,0)
    rows=v[e,k]*(take>=0)[:,:,None]
    cols=u.transpose(0,2,1)[e,k]*s[e,k][:,:,None]
    aa=torch.cat([a.expand(n,-1,-1,-1),prior.tensor(rows).unsqueeze(2)],2)
    bb=torch.cat([b.expand(n,-1,-1,-1),prior.tensor(cols).unsqueeze(-1)],3)
    return aa,bb


def frozen_pack(plain,directions,selection):
    return m.cat([m.shadows(plain,directions),m.merge(plain,directions,selection)])


def squared_delta(states):
    # Frobenius norms in the small Gram matrices. Row zero is the ordinary endpoint.
    a,b=states
    a=torch.cat([a,a[0:1].expand_as(a)],dim=2).double()
    b=torch.cat([b,-b[0:1].expand_as(b)],dim=3).double()
    t=(a@a.transpose(-2,-1))*(b.transpose(-2,-1)@b)
    return t.sum((1,2,3)).clamp_min(0).cpu().numpy()


def measure(cache,states,idx,probes):
    raw=margins(cache,states,idx,chunk=256)
    delta=raw-raw[:1]
    probs=margins(cache,states,np.concatenate([v for v,_ in probes]),native=False)
    cuts=np.cumsum([len(v) for v,_ in probes])[:-1]
    scores=np.stack([probe_metrics(q,p) for q,(_,p) in zip(np.split(probs,cuts,axis=1),probes)])
    return pack(raw>0),np.stack([squared_delta(states),np.mean(delta**2,1),
                                 ((raw>0)!=(raw[0]>0)).mean(1)],axis=1),scores


def timing(cache,c,j,plans,idx):
    order=cache.order[j]
    seq=[plans[i] for i in order]
    taught,n=prior.lesson(cache,seq[4][0],c,j,0)
    if not n:
        return
    cache.choose(seq[0][0][0])
    plain=m.initial()
    for plan in seq[:4]:
        plain=cache.train(plain,plan[0])
    guide=cache.train(plain,taught)
    original=cache.train(plain,seq[4][0])
    trial=prior.Pending(cache,original,guide,4)
    current=original
    for t in (5,6):
        trial.advance(t,seq[t])
        current=cache.train(current,seq[t][0])
    probes=[q[1] for q in seq[:7]]
    keep,diag=trial.screen(probes)
    # Selection was computed at t=7. This retrospective joint shadow is a diagnostic only.
    joint=m.merge(original,trial.dirs,keep)
    for t in (5,6):
        joint=cache.train(joint,seq[t][0])
    early=m.cat([trial.state,joint])
    late=apply_raw(current,trial.dirs,take_grid(keep))
    deployed=frozen_pack(current,trial.dirs,keep)
    measures=[measure(cache,st,idx,probes) for st in (early,late,deployed)]
    pred,impact,probe=map(np.stack,zip(*measures))
    assert np.array_equal(pred[1,0],pred[2,0])
    return dict(j=j,keep=keep,diag=diag,pred=pred,impact=impact,probe=probe,
                width=len(idx),original=pack(cache.predict(current,idx)[0]))


def main():
    start=time.time()
    cache,_,groups=setup()
    for c,plans in enumerate(groups):
        idx=np.r_[np.flatnonzero(cache.rr[:,0]==-1),np.concatenate([x[2] for x in plans])]
        rank=project(cache,c,plans,idx)
        records=[]
        for j in range(len(cache.order)):
            x=timing(cache,c,j,plans,idx)
            if x is not None:
                records.append(x)
                if len(records)%8==1:
                    print('window',c,j,len(records),round(time.time()-start,1),flush=True)
        assert len(records)==(31,27)[c]
        write_group(c,**rank,**{k:np.stack([x[k] for x in records]) for k in records[0]})
    done(start,diagnostic=True)


if __name__=='__main__':
    main()
