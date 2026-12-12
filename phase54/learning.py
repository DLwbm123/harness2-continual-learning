"""Fit the same frozen representation and compare absolute and paired error terms."""
import torch
import math
from core import head_parts,base_state,map_to_offset


def unit(feats,head):
    h=base_state(feats)
    u,_=head_parts(head)
    rms=(h.square().mean(1)+1e-6).sqrt()
    x=h/(rms[:,None]*math.sqrt(h.size(-1)))
    return x,h@u/rms


def offset(w,head):
    return map_to_offset(w,(math.sqrt(2048.),1.),head,"shared")


def solve(x,b,perm=None,reg=.01):
    x=x.double()
    b=b.double()
    a=x.T@x
    rhs=x.T@b
    if perm is not None:
        i=torch.tensor(perm,device=x.device)
        d=x[1::2][i]-x[::2]
        r=b[1::2][i]-b[::2]
        a.addmm_(d.T,d)
        rhs.add_(d.T@r)
    a.diagonal().add_(reg)
    w=torch.cholesky_solve(rhs[:,None],torch.linalg.cholesky(a)).flatten()
    assert torch.isfinite(w).all()
    return w.float()
