"""Identical prompts under informative, uninformative, and reversed binary correspondence."""
import numpy as np
import torch
from torch.nn import functional as F
from runner import prior,m,tr,est
from imprint import ordinary
from continuation import main

ARMS=list('OPFZVKHUWANC')


def replace(teacher,plan,neutral):
    ids,y,w=teacher
    s=len(plan[0])
    labels=y[s:]
    assert ((labels==1)|(labels==0)).all()
    assert ((labels[::2]+labels[1::2])==1).all()
    assert torch.equal(w[s::2],w[s+1::2])
    target=labels*.0+.5 if neutral else 1.-labels
    assert torch.allclose((target*w[s:]).sum(),(labels*w[s:]).sum())
    return ids,torch.cat([y[:s],target]),w


def ranked(cache,state,plan,target,teacher,original):
    ids,y,w=teacher
    split=len(plan[0])
    a,b=[x.detach().clone().requires_grad_() for x in state]
    batch=cache.batch(ids)
    opt=torch.optim.AdamW([a,b],lr=.0005,weight_decay=.01,foreach=False)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        z=cache.score((a,b),batch)[0]
        if original:
            base=(F.binary_cross_entropy_with_logits(z[:split],y[:split],reduction='none')*w[:split]).sum()
        else:
            base=.75*target.nll(z[:split])
        response=z[split:].view(-1,2)
        sign=2*y[split::2]-1
        margin=sign*(response[:,0]-response[:,1])/2
        loss=base-(F.logsigmoid(margin)*2*w[split::2]).sum()
        assert loss.isfinite()
        loss.backward()
        if original:
            with torch.no_grad():
                norm=(a.grad.square().sum((1,2,3))+b.grad.square().sum((1,2,3))).sqrt()
                scale=(1/(norm+1.e-6)).clamp_max(1.).view(-1,1,1,1)
                a.grad.mul_(scale)
                b.grad.mul_(scale)
        else:
            torch.nn.utils.clip_grad_norm_([a,b],1.,foreach=False,error_if_nonfinite=True)
        opt.step()
    return a.detach(),b.detach()


def branch(cache,c,j,plans,targets,original):
    order=cache.order[j]
    active=cache.choose(plans[order[0]][0][0])
    paths={0:m.initial()}
    post=[None]*8
    states=[]
    for u,t in enumerate(order[:6]):
        plan,_,test=plans[t]
        def step(model,extra=None):
            return ordinary(cache,model,plan,targets[t],original,extra)
        models={k:step(state) for k,state in paths.items()}
        if u==4:
            teacher,count=prior.lesson(cache,plan,c,j,0)
            if count:
                for i,arm in enumerate([teacher,replace(teacher,plan,True),replace(teacher,plan,False)]):
                    models[1+i]=step(paths[0],arm)
                models[4]=ranked(cache,paths[0],plan,targets[t],teacher,original)
        paths=models
        if u>=4:
            states.append(est.snapshot({k:v for k,v in models.items() if k<=1},cache))
        if u<5:
            post[t]=cache.predict(paths[0],test)[0]
    return active,count,paths,states,post


def centered(p,f,z,scale):
    return tuple((x.double()+scale*(a.double()-b.double())).float() for x,a,b in zip(p,f,z))


def models(paths):
    p,f,z,v,k=[paths.get(j,paths[0]) for j in range(5)]
    h=centered(p,f,z,1.)
    u=centered(p,f,v,.5)
    w=tuple((a.double()*.5+b.double()*.5).float() for a,b in zip(f,v))
    return [p,f,z,v,k,h,u,w]


@torch.no_grad()
def factor(cache,paths,states,probes,pair,context):
    arms=models(paths)
    base=arms[0]
    diag=torch.stack([torch.stack([(x-y).norm()/y.norm().clamp_min(1.e-20)
                                   for x,y in zip(s,base)]) for s in arms[1:]])
    return arms,[diag],dict(counterfactual=diag.cpu().numpy())


if __name__=='__main__':
    main(job=189,arms=ARMS,reference=6,factor=factor,threshold=True,starter=branch)
