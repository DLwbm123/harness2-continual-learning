"""No probe answers, group boundaries, future prefixes or per-request task tags."""
import torch
import torch.nn.functional as F


def temperature(xs):
    groups=len(xs)
    x=torch.cat(xs).double()
    n=torch.as_tensor([len(s) for s in xs],device=x.device,dtype=torch.double)
    assert n.min()>=8
    membership=torch.repeat_interleave(torch.arange(groups,device=x.device),n.long(),output_size=len(x))
    one=F.one_hot(membership,groups).double()
    counts=one.T@x
    pair_sum=counts.square().sum(1)-one.T@x.square().sum(1)
    mu=counts/n[:,None]
    self_mean=pair_sum/(n*(n-1))
    score=2.*(x@mu.T)-self_mean
    # Leave out x_i from BOTH terms for its own group.
    row=torch.arange(len(x),device=x.device)
    size=n[membership]
    prod=(x*(counts[membership]-x)).sum(1)
    own=2*prod/(size-1)-(pair_sum[membership]-2*prod)/((size-1)*(size-2))
    score[row,membership]=own
    delta=score-own[:,None]
    lo,hi=x.new_tensor(0.),x.new_tensor(4096.)
    weight=1./size
    for _ in range(16):
        mid=(lo+hi)*.5
        grad=(((delta*mid).softmax(1)*delta).sum(1)*weight).sum()
        lo,hi=torch.where(grad<=0,mid,lo),torch.where(grad<=0,hi,mid)
    return mu,self_mean,(lo+hi)*.5


def likelihood(s):
    return (s-s.amax(dim=-1,keepdim=True)).clamp_min(-30.).exp()


def filter_prefix(score):
    # Product at i is A_i ... A_0. A later matrix can never affect earlier output.
    batch,d,k=score.shape
    emission=likelihood(score)
    transition=torch.eye(k,dtype=score.dtype,device=score.device)*(63./64.)+1./(64*k)
    state=emission[...,None]*transition
    length=1
    while length<d:
        right=state[:,length:]@state[:,:-length]
        right=right/right.sum(dim=(-2,-1),keepdim=True)
        state=torch.cat((state[:,:length],right),1)
        length*=2
    prob=state.sum(-1)
    return prob/prob.sum(-1,keepdim=True)


def sequential(score):
    p=torch.ones_like(score[0])/score.shape[-1]
    logs=[]
    for ell in likelihood(score):
        p=(p*(63./64.)+1./(64*len(p)))*ell
        p=p/p.sum()
        logs.append(p)
    return torch.stack(logs)


def decide(xs,x,order):
    if len(xs)==1:
        return order.new_zeros((5,len(x))),0.
    mu,self_mean,beta=temperature(xs)
    affinity=2*(x.double()@mu.T)-self_mean
    p=filter_prefix(affinity[order]*beta)
    assert torch.isfinite(p).all()
    chosen=torch.zeros_like(order).scatter_(1,order,p.argmax(-1))
    # The last-16 comparison uses only positions through the current request.
    cum=affinity[order[0]].cumsum(0)
    rolling=cum-torch.cat((torch.zeros_like(cum[:16]),cum[:-16]))
    past=torch.zeros_like(order[0]).scatter_(0,order[0],rolling.argmax(-1))
    return torch.stack((chosen[0],past,affinity.argmax(1),chosen[1],chosen[2])),float(beta)
