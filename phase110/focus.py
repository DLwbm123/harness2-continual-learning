"""Use historical leave-one-out associations to test local concentration. No domain labels."""
from functools import lru_cache
import math
import torch
import torch.nn.functional as F
from window import match


@lru_cache(None)
def coefficients(device):
    return torch.tensor([[math.comb(n,k) if k<=n else 0 for k in range(17)]
                          for n in range(17)],dtype=torch.double,device=device)


def reference(xs):
    # Calculate assignment rates under an equal-weight mixture of previous support sets.
    x=torch.cat(xs).double()
    n=torch.as_tensor([len(s) for s in xs],device=x.device,dtype=torch.double)
    group=torch.repeat_interleave(torch.arange(len(xs),device=x.device),n.long(),output_size=len(x))
    labels=F.one_hot(group,len(xs)).double()
    sums=labels.T@x
    sq=sums.square().sum(1)-labels.T@x.square().sum(1)
    score=2.*(x@sums.T)/n-sq/(n*(n-1))
    rows=torch.arange(len(x),device=x.device)
    k=n[group]
    dots=(x*(sums[group]-x)).sum(1)
    score[rows,group]=2*dots/(k-1)-(sq[group]-2*dots)/((k-1)*(k-2))
    ranks=F.one_hot(score.argmax(1),len(xs)).double()
    freq=(labels.T@ranks/n[:,None]).mean(0)
    return (freq*len(x)+1.)/(len(x)+len(xs))


def tails(prior):
    # Exact binomial sums given the plug-in null rates. No independence claim for real traffic.
    n=torch.arange(17,device=prior.device)[None,:,None]
    k=n.transpose(1,2)
    q=prior[:,None,None]
    b=coefficients(prior.device)[None]*q.pow(k)*(1.-q).pow((n-k).clamp_min(0))
    return b.flip(-1).cumsum(-1).flip(-1)


def decide(xs,x,order):
    k=len(xs)
    if k==1:
        route=torch.zeros_like(order)
        return route,torch.ones_like(order,dtype=torch.bool),[1.]
    prior=reference(xs)
    selection=match(xs,x,order)
    winner=selection[:-1]
    single=selection[-1]
    cumulative=F.one_hot(single[order],k).cumsum(1)
    counts=cumulative-torch.cat([torch.zeros_like(cumulative[:,:16]),cumulative[:,:-16]],dim=1)
    observed=winner.gather(1,order)
    total=counts.gather(2,observed[...,None]).squeeze(2)
    size=(torch.arange(order.shape[1],device=x.device)+1).clamp_max(16)
    probability=tails(prior)[observed,size[None],total]
    # Multiple possible winners per window. This is an operational gate, not a reported p-value.
    use=(probability*k<.05)
    return winner,torch.zeros_like(use).scatter_(1,order,use),prior.tolist()
