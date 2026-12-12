"""Compare an old frozen prediction histogram to an unknown new source, causally."""
import math
import torch
import torch.nn.functional as F
from config import WINDOW


def counts(raw):
    return torch.bincount(raw,minlength=77).double()


def logbase(b):
    total=b.sum(-1)
    a=b.new_tensor(0.5)
    return (torch.lgamma(77*a)-torch.lgamma(77*a+total)+
            (torch.lgamma(b+a)-torch.lgamma(a)).sum(-1))


def test(n,h):
    # An ordered sequence is compared to the same ordered sequence under the null.
    logp=(h+.5).log()-(h.sum(1,keepdim=True)+38.5).log()
    largest,index=(n@logp.T).max(-1)
    use=largest-logbase(n)>=math.log(9*len(h))
    return index,use


def histories(y,width=WINDOW):
    tags=F.one_hot(y,77).double()
    c=F.pad(tags.cumsum(0),(0,0,1,0))
    i=torch.arange(1,len(c),device=y.device)
    return c[1:]-c[(i-width).clamp_min(0)]


def find(y,h,width=WINDOW):
    win=histories(y,width)
    where,take=test(win,h)
    return torch.where(take,where,-1),where


def install(y,h):
    if h is None:
        return 0
    best,match=test(counts(y)[None],h)
    return int(best) if bool(match) else len(h)
