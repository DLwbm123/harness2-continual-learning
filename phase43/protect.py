"""A single low-rank policy for all operations, with bounded past-function constraints."""
from pathlib import Path
import sys
import math
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase41" if (ROOT/"phase41").is_dir() else "trial41")))
from layers import Runtime,Offset,design,base_state,cached
D_H,D_E=2048,128*768
LIMIT=16
POLICIES=("last","increment","pca","shared","expert","protect","replay")


def scale(first):
    h=base_state(first)
    return (float(h.square().sum(1).mean().sqrt()),
            float(first[3].float().square().sum((1,2)).mean().sqrt()))


def head_parts(head):
    norm,rows=head
    u=norm.float()*(rows[0].float()-rows[1].float())
    return u,u/u.square().sum()


def data(feats,y,head):
    h=base_state(feats)
    u,_=head_parts(head)
    init=h@u
    desired=(h.square().mean(1)+1e-6).sqrt()*(2*y.float()-1)*math.log(9.)
    return init,desired-init


def dimensions(name):
    return D_H if name=="shared" else D_E if name=="expert" else D_H+D_E


def inputs(feats,scales,name):
    h,e=scales
    if name=="shared":
        return base_state(feats)/h
    z=design(feats,torch.arange(128,device=feats[0].device))
    z.div_(e)
    if name=="expert":
        return z
    return torch.cat([base_state(feats)/h,z],dim=1).div_(math.sqrt(2))


def map_to_offset(w,scales,head,name):
    h,e=scales
    _,b=head_parts(head)
    if name=="shared":
        return Offset(w.new_zeros((128,768)),w/h,b)
    if name=="expert":
        return Offset(w.reshape(128,768)/e,torch.zeros_like(b),b)
    return Offset(w[D_H:].reshape(128,768)/(e*math.sqrt(2)),w[:D_H]/(h*math.sqrt(2)),b)


def project(x,basis):
    if not len(basis):
        return x
    return torch.addmm(x,x@basis.T,basis,alpha=-1.)


def append_one(q,x):
    direction=x[None]
    # Orthogonalize twice for nearly dependent protected means.
    for _ in range(2):
        direction=project(direction,q)
    norm=direction.norm()
    if norm.item()<1e-5:
        return q
    return torch.cat([q,direction/norm])


def protect(q,x,y,before,after,grouped):
    start=len(q)
    count=[]
    if grouped:
        confirmed=(after>0)==y
        previous=(before>0)==y
        pieces=[]
        for truth in (False,True):
            for matched in (False,True):
                group=x[confirmed & (y==truth) & (previous==matched)]
                count.append(len(group))
                if len(group):
                    center=group.mean(0)
                    q=append_one(q,center)
                    pieces.append((group-center)/math.sqrt(len(group)))
        if not pieces:
            return q,count
        rest=torch.cat(pieces)
        del pieces
    else:
        rest=x
    rest=project(rest,q)
    gram=rest@rest.T
    val,vec=torch.linalg.eigh(gram)
    cutoff=max(1e-10,1.e-7*float(val[-1]))
    indices=[i for i in range(len(val)-1,max(-1,len(val)-1-LIMIT),-1) if val[i]>cutoff]
    axes=vec[:,indices].T@rest
    for direction in axes:
        if len(q)>=start+LIMIT:
            break
        q=append_one(q,direction)
    assert len(q)<=start+LIMIT
    return q,count


class Update:
    def __init__(self,mode,device="cuda"):
        self.mode=mode
        self.w=torch.zeros(dimensions(mode),device=device)
        self.q=self.w.new_empty((0,len(self.w)))

    @torch.no_grad()
    def learn(self,x,y,init,rhs):
        assert x.size(1)==len(self.w)
        overwrite=self.mode in ("last","replay")
        if overwrite:
            self.w.zero_()
        last=x@self.w
        r=rhs-last
        train=project(x,self.q)
        gram=train@train.T
        reg=(.01*gram.diagonal().mean()).clamp(min=1e-8)
        gram.diagonal().add_(reg)
        factor=torch.linalg.cholesky(gram)
        beta=torch.cholesky_solve(r[:,None],factor).flatten()
        step=train.T@beta
        step=project(step[None],self.q).flatten()
        leakage=float((self.q@step).abs().max()) if len(self.q) else 0.
        self.w.add_(step)
        assert torch.isfinite(self.w).all()
        after=init+x@self.w
        before=init+last
        counts=[]
        if self.mode in ("protect","shared","expert","pca"):
            self.q,counts=protect(self.q,x,y,before,after,self.mode!="pca")
        err=float((self.q@self.q.T-torch.eye(len(self.q),device=x.device)).abs().max()) if len(self.q) else 0.
        assert err<0.002 and torch.isfinite(after).all()
        return dict(n=len(y),rank=len(self.q),groups=counts,leak=leakage,orthogonality=err,
                    regularizer=float(reg),fixed=int((((before>0)!=y)&((after>0)==y)).sum()),
                    broken=int((((before>0)==y)&((after>0)!=y)).sum()),
                    bytes=4*(self.q.numel()+self.w.numel()))
