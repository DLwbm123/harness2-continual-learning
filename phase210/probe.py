"""Identify pre/post training-side differential responses, without any evaluation split."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from stream import setup,ordinary,neutral,center
from runner import Censored,m,tr,prior,extend,write_group,done


def context(cache):
    idx,_=extend(cache,214,'contrast')
    rr=cache.rr[idx]
    result={}
    for code in np.unique(rr[:,1]):
        chunks=[]
        for held in (0,1):
            subset=idx[(rr[:,1]==code)&(rr[:,3]==held)]
            assert np.array_equal(cache.rr[subset,5].reshape(-1,2),np.tile([1,0],(len(subset)//2,1)))
            chunks.append(subset)
        result[code]=chunks
    return result


def pair(y):
    return .5*(y[...,::2]-y[...,1::2])


def similarity(x,y):
    return (x*y).sum()/((x.norm()*y.norm()).clamp_min(1.e-25))


@torch.no_grad()
def diagnose(cache,p,f,z,axis,synthetic,actual):
    h=center(p,f,z)
    rp,rf,rz,rh=[tr.row(v,axis) for v in (p,f,z,h)]
    target=rf-rz
    made=rh-rp
    diff=made-target
    d=torch.einsum('h,ehr->er',axis,h[1][0].double())
    dp=torch.einsum('h,ehr->er',axis,p[1][0].double())
    dx=torch.einsum('h,ehr->er',axis,(f[1][0]-z[1][0]).double())
    tiny=1.e-24
    cond=(diff.norm(dim=1)/d.norm(dim=1).clamp_min(tiny)/h[0][0].norm(dim=(1,2)))
    state=m.cat([tr.project(v,axis) for v in (rp,rf,rz,rh,rp+target)])
    metrics=[target.norm(),made.norm(),diff.norm()/target.norm().clamp_min(tiny),similarity(target,made),
             d.norm(dim=1).min(),dp.norm(dim=1).min(),dx.norm(),cond.max(),(cond>.05).sum()]
    raw=[]
    for ids in [synthetic[0],synthetic[1],actual]:
        pos=cache.batch(ids)
        a,b,c,e,l=cache.score(state,pos).double()
        y=b-c
        r=e-a
        v=l-a
        assert torch.isfinite(y).all()
        common=(y.mean().square()/y.square().mean().clamp_min(tiny))
        metrics.extend([y.mean(),r.mean(),y.std(),r.std(),similarity(y,r),similarity(y,v),common,
                        (r-y).abs().mean(),(v-y).abs().mean()])
        if len(raw)<2:
            raw.append((pair(y),pair(r)))
    return torch.stack(metrics).cpu().numpy(),torch.stack([torch.stack(q) for q in raw])


def main():
    begin=time.time()
    cache,groups,plans=setup()
    bank=context(cache)
    axis=tr.discriminant(cache)
    for c,group in enumerate(groups):
        targets=[Censored(v[0]) for v in group]
        records=[]
        for cond in (0,1):
            for j,order in enumerate(cache.order):
                chosen,n=prior.lesson(cache,plans[c][order[4]][0],c,j,0)
                if not n:
                    continue
                cache.choose(plans[c][order[0]][0][0])
                codes=[cache.rr[plans[c][t][0][0][0],5] for t in order[:6]]
                syn=[np.concatenate([bank[k][i] for k in codes]) for i in range(2)]
                actual=np.concatenate([plans[c][t][1][0] for t in order[:6]])
                p=m.initial()
                vals=[];effects=[]
                for u,t in enumerate(order[:6]):
                    plan=plans[c][t][0]
                    def step(x,s=None):
                        return ordinary(cache,x,plan,targets[t],cond==0,s)
                    if u==4:
                        f,z=step(p,chosen),step(p,neutral(chosen,plan))
                    if u==5:
                        f,z=step(f),step(z)
                    p=step(p)
                    if u>=4:
                        v,res=diagnose(cache,p,f,z,axis,syn,actual)
                        vals.append(v)
                        effects.append(res)
                s0,s1=effects
                persistence=[]
                for a,b in zip(s0,s1):
                    i,k=a
                    y,r=b
                    persistence.append(torch.stack([i.abs().mean(),y.abs().mean(),r.abs().mean(),
                        similarity(y,r),similarity(i,y),((i>0)&(y>0)).float().mean(),
                        ((y>0)==(r>0)).float().mean(),torch.minimum(i,y).clamp_min(0).mean(),
                        y.mean(),r.mean(),(y>0).float().mean()]).cpu().numpy())
                records.append((cond,j,n,vals,persistence))
            print('done',c,cond,len(records),flush=True)
        write_group(c,keys=np.array([v[:3] for v in records]),terms=np.array([v[3] for v in records]),
                    pers=np.array([v[4] for v in records]))
    done(begin,train_gt=False,sets=['training only'])


if __name__=='__main__':
    main()
