"""Effective expert-row transport and functional consolidation at a true task boundary."""
import sys
import numpy as np
import torch
from torch.nn import functional as F
import stream
import sources
from runner import tr,m,est
from probe import context,pair

RAW=['O','P','F','Z','H','T','W','I','L','B','V','UF','UZ','UH','UT','UW','UV']
CORR=[(name+'c',RAW.index(name),RAW.index(name)) for name in ('H','T','W','V')]
CORR+=[('Pc' if name=='H' else 'P'+name+'c',1,RAW.index(name)) for name in ('H','T','W','V')]


def load(cache):
    return sources.load(cache)[0],context(cache)


def representative(count,info):
    return count>0


def staged(cache,c,j,table,state,step,current,get_saved):
    teacher,n=get_saved()
    plain5=step(state,4)
    p=step(plain5,5)
    if not n:
        return plain5,p,n,[]
    items=table[(table[:,0]==c)&(table[:,1]==j)&(table[:,2]==4)]
    generic=sources.material(current(4),items,n)
    assert torch.equal(generic[2],teacher[2])
    trains=[]
    for lesson in (teacher,generic):
        f5=step(state,4,lesson)
        z5=step(state,4,stream.neutral(lesson,current(4)))
        f=step(f5,5)
        z=step(z5,5)
        trains.append((f5,z5,f,z))
    return plain5,p,n,trains


def design(cache,base,ids):
    x,main,skip=cache.batch(ids)
    a,b=base
    low=torch.einsum('eni,eri->ner',x,a[0])
    edit=torch.einsum('ner,ehr->nh',low,b[0])
    rms=((main+skip+edit).double().square().mean(-1)+1.e-6).sqrt()
    return x.transpose(0,1).reshape(len(ids),-1).double()/rms[:,None]


def matrix(cache,base,probes):
    out=[]
    for i,(pos,_) in enumerate(probes[:5]):
        ids=pos[cache.rr[pos,2]<20]
        z=design(cache,base,ids)
        out.append(z if i==0 else z.mean(0,keepdim=True))
    return torch.cat(out)


def rebuild(anchor,axis,wanted):
    a,b=anchor
    r=tr.row(anchor,axis)
    d=torch.einsum('h,ehr->er',axis,b[0].double())
    delta=wanted-r
    norm=d.square().sum(1)
    gain=torch.where(norm>1.e-18,1./norm.clamp_min(1.e-18),0.)
    step=(gain[:,None]*d)[:,:,None]*delta[:,None,:]
    rel=step.norm(dim=(1,2))/a[0].double().norm(dim=(1,2)).clamp_min(1.e-12)
    step*=torch.clamp(.5/rel.clamp_min(1.e-24),max=1.)[:,None,None]
    result=(a.double()+step[None]).float(),b
    error=(tr.row(result,axis)-wanted).norm()
    assert torch.isfinite(error)
    assert (((result[0]-a).norm(dim=(2,3))/a.norm(dim=(2,3)))<.50001).all()
    return result,torch.stack((error,rel.max(),(rel>.5).sum().double(),(norm<=1.e-18).sum().double()))


class System:
    """Solve in the natural metric of A, conditional on each expert's B."""
    def __init__(self,anchor,axis):
        d=torch.einsum('h,ehr->er',axis,anchor[1][0].double())
        self.scale=d.norm(dim=1).repeat_interleave(anchor[0].shape[-1])
        self.scale[self.scale<1.e-9]=0

    def fit(self,x,wanted,prior):
        # Keep the target change relative to P. Adjust the proposed prior, not the baseline.
        rhs=wanted-x@prior.flatten()
        z=x*self.scale[None]
        norm=z.norm(dim=1)
        use=norm>1.e-10
        if not use.any():
            return prior
        design=z[use]/norm[use,None]
        rhs=rhs[use]/norm[use]
        kernel=design@design.T
        kernel.diagonal().add_(.01)
        sol=torch.linalg.solve(kernel,rhs)
        delta=self.scale*(design.T@sol)
        return prior+delta.view_as(prior)


def check(cache,axis,p,candidate,probes,hold):
    proj=lambda v:tr.project(tr.row(v,axis),axis)
    weights=m.cat([proj(p),proj(candidate)])
    val=est.score(cache,weights,hold)
    sign=torch.as_tensor(2*cache.rr[hold,5]-1,device=val.device)
    score=F.logsigmoid(val*sign).mean(1)
    shape=pair(val).mean(1)
    both=((val*sign)>0).view(2,-1,2).all(2).double().mean(1)
    natural=[]
    for ids,obj in probes[:5]:
        z=est.score(cache,weights,ids)
        natural.append(obj.evaluate(z)[:,1])
    natural=torch.stack(natural)
    level=natural[:,1]-natural[:,0]
    result=torch.stack([score[1]-score[0],level[0],level[1:].mean(),shape[1]-shape[0],both[1]-both[0]])
    return result


@torch.no_grad()
def candidate(cache,axis,p,train,probes,ctx,old,compact=False):
    f5,z5,f,z=train
    h=stream.center(p,f,z)
    rp=tr.row(p,axis)
    prior=tr.row(f,axis)-tr.row(z,axis)
    t,dt=rebuild(h,axis,rp+prior)
    fit,hold=ctx
    projected=m.cat([tr.project(tr.row(v,axis),axis) for v in (f5,z5,f,z,h,t,p)])
    a,b,c,d,hv,tv,pv=cache.score(projected,cache.batch(fit)).double()
    q0=pair(a-b)
    q1=pair(c-d)
    def antisymmetric(s):
        return torch.stack([s,-s],1).flatten()
    target=antisymmetric(torch.minimum(q0,q1).clamp_min(0.))
    current=antisymmetric(q1.clamp_min(0.))
    new=design(cache,tr.project(rp,axis),fit)
    zero=old.new_zeros(len(old))
    metric=System(h,axis)
    def fit_model(x,y):
        v=metric.fit(x,y,prior)
        return rebuild(h,axis,rp+v)
    combined=torch.cat([new,old])
    w,dw=fit_model(combined,torch.cat([target,zero]))
    result=check(cache,axis,p,w,probes,hold)
    yes=bool((result[0]>1.e-10)&(result[1]>=0)&(result[2]>=0))
    v=w if yes else p
    aux=[]
    if not compact:
        for x,y in ((combined,torch.cat([current,zero])),(new,target),(old,zero)):
            aux.append(fit_model(x,y)[0])
    wc=tr.project(tr.row(w,axis),axis)
    response=cache.score(wc,cache.batch(fit))[0].double()-pv
    diag=torch.stack([(q0>0).double().mean(),(q1>0).double().mean(),
                      ((q0>0)&(q1>0)).double().mean(),target.abs().mean(),
                      (hv-pv-(c-d)).abs().mean(),(tv-pv-(c-d)).abs().mean(),
                      (tv-pv-target).abs().mean(),(response-target).abs().mean(),
                      prior.norm(),(tr.row(w,axis)-rp).norm()])
    stats=torch.cat([result,dt,dw,diag])
    assert torch.isfinite(stats).all()
    return [f,z,h,t,w,*aux,v],stats.cpu().numpy(),int(yes)


def branch(cache,bank,c,j,state,step,current,get_saved,probes,axis):
    table,probes_by_code=bank
    plain5,p,n,trains=staged(cache,c,j,table,state,step,current,get_saved)
    if not n:
        return [p]*(len(RAW)-1),plain5,n,dict(metrics=np.zeros((2,23)),gate=np.zeros(2,int))
    code=cache.rr[current(5)[0][0],5]
    old=matrix(cache,tr.project(tr.row(p,axis),axis),probes)
    models=[p]
    stats=[]
    gates=[]
    for i,s in enumerate(trains):
        out,numbers,v=candidate(cache,axis,p,s,probes,probes_by_code[code],old,compact=bool(i))
        models.extend(out)
        stats.append(numbers)
        gates.append(v)
    return models,plain5,n,dict(metrics=np.stack(stats),gate=np.array(gates))


if __name__=='__main__':
    stream.main(sys.modules[__name__],214)
