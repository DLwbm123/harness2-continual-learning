"""No model or corpus dependencies. Work with one-hot coordinates before output scaling."""
import math
import torch
import torch.nn.functional as F

REG=.01


def simplex(score):
    ordered=score.sort(1,descending=True).values
    cum=ordered.cumsum(1)-1
    index=torch.arange(1,score.shape[1]+1,device=score.device)
    cutoff=(ordered*index>cum).sum(1,keepdim=True)
    assert (cutoff>0).all()
    shift=cum.gather(1,cutoff-1)/cutoff
    return (score-shift).clamp_min(0)


def face(score,ok):
    # All allowed columns are exactly enumerated. Invalid scores cannot alter the threshold.
    available=torch.where(ok)[1].view(len(score),7)
    q=simplex(score.gather(1,available))
    return torch.zeros_like(score).scatter_(1,available,q)


def uncertainty(score,table):
    p=simplex(score)
    groups=F.one_hot(table,num_classes=11).float()
    masses=p@groups
    squared=p.square()@groups
    total=(1-p.square().sum(1)).clamp_min(0)
    left=(1-(squared/masses.clamp_min(1.e-30)).sum(1)).clamp_min(0)
    assert (left<=total+2.e-5).all()
    return total,left


def root(x):
    a=x.double().T@x.double()
    a.diagonal().add_(REG)
    return torch.linalg.cholesky(a)


def influence(batch,factor):
    b=batch.double().T
    inverse=torch.cholesky_solve(b,factor)
    size=(b*inverse).sum(0)-REG*inverse.square().sum(0)
    assert size.min()>=-1.e-8
    return size.clamp_min(0).float()


def solve(x,y,factor):
    return torch.cholesky_solve(x.double().T@y.double(),factor).float()


def objective(x,w,observed,y,ok):
    z=x@w
    q=face(z,ok)
    r=torch.where(observed[:,None],y,q)
    return float((z-r).square().double().sum()+REG*w.square().double().sum())


def onehot(y):
    return F.one_hot(y,num_classes=77).float()


def readout(w):
    return (w-w.mean(1,keepdim=True))*math.log(9.*76)


def fit_short(x,ok,factor,observed,labels,initial=None,variant="projected"):
    """For fixed confirmations this is alternating minimization of a convex quadratic on faces."""
    train_y=onehot(labels)
    if bool(observed.all()):
        return solve(x,train_y,factor),None
    if initial is None:
        initial=solve(x[observed],train_y,root(x[observed]))
    if variant=="anchor":
        return initial,None
    if variant=="hard":
        scores=(x@initial).masked_fill(~ok,-torch.inf)
        target=onehot(scores.argmax(1))
        target[observed]=train_y
        return solve(x,target,factor),None
    assert variant in ("projected","fixed")
    a=torch.zeros((len(x),77),device=x.device)
    a[observed]=train_y
    w=initial
    start=objective(x,w,observed,a,ok)
    for _ in range(12):
        q=face(x@w,ok)
        q[observed]=train_y
        w=solve(x,q,factor)
    end=objective(x,w,observed,a,ok)
    assert math.isfinite(end) and end<=start+max(1.e-4,1.e-6*start),(start,end)
    return w,[start,end]
