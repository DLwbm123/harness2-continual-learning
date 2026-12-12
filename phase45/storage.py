"""Fixed byte allowance, compressed historical prediction costs and native expert support."""
from pathlib import Path
import sys
import importlib.util
import math
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREV=ROOT/("phase43" if (ROOT/"phase43").exists() else "trial43")
sys.path.insert(0,str(PREV))
from protect import (D_H,D_E,Update,scale,data,inputs,map_to_offset,Runtime,cached,project)
spec=importlib.util.spec_from_file_location("ops43",PREV/"experiment.py")
ops=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)

CAP=19668992
RESERVE=1024
BLOCK=(CAP-4*(D_H+D_E))//3
NAMES=("protect","hard","soft16","energy","shared","expert","soft","replay")
REG=.01


def columns(active,expert):
    dev=active.device
    ids=(active[:,None]*768+torch.arange(768,device=dev)).flatten()
    if expert:
        return ids
    return torch.cat([torch.arange(D_H,device=dev),ids+D_H])


def compress(x,y,initial,final,capacity,grouped):
    rows=[]
    sizes=[]
    if grouped:
        region=y.long()*4+((initial>0)==y).long()*2+((final>0)==y).long()
        chunks=[]
        for r in range(8):
            part=x[region==r]
            sizes.append(len(part))
            if len(part):
                mu=part.mean(0)
                rows.append(mu*math.sqrt(len(part)))
                chunks.append(part-mu)
        centered=torch.cat(chunks)
    else:
        centered=x
    slots=min(capacity-len(rows),len(centered))
    assert slots>0
    # Top right singular vectors multiplied by singular values using the smaller Gram.
    gram=centered@centered.T
    val,vec=torch.linalg.eigh(gram)
    keep=val[-slots:]>max(float(val[-1])*1.e-8,1.e-10)
    residual=vec[:,-slots:][:,keep].T@centered
    summary=torch.cat([torch.stack(rows),residual]) if rows else residual
    ratio=float(summary.square().sum()/x.square().sum())
    assert len(summary)<=capacity and 0.<ratio<=1.0001
    return summary.contiguous(),sizes,ratio


def ridge(x,target):
    gram=x@x.T
    gram.diagonal().add_(REG)
    coeff=torch.cholesky_solve(target[:,None],torch.linalg.cholesky(gram))
    return (x.T@coeff).flatten()


class Bounded:
    def __init__(self,name,device="cuda"):
        self.name=name
        self.expert=name=="expert"
        self.w=torch.zeros(D_E if self.expert else D_E+D_H,device=device)
        self.blocks=[]

    def memory_bytes(self):
        return self.w.numel()*4+sum(t.numel()*4+ids.numel()*ids.element_size()
                                     for ids,t in self.blocks)

    def unpack(self):
        out=self.w.new_zeros((sum(len(t) for _,t in self.blocks),len(self.w)))
        i=0
        for ids,t in self.blocks:
            out[i:i+len(t),columns(ids,self.expert)]=t
            i+=len(t)
        return out

    @torch.no_grad()
    def learn(self,x,y,init,rhs,active):
        old=self.unpack()
        prior=x@self.w
        residual=rhs-prior
        if len(old)==0:
            step=ridge(x,residual)
        elif self.name=="hard":
            basis=torch.linalg.qr(old.T,mode="reduced").Q.T
            projected=project(x,basis)
            step=project(ridge(projected,residual)[None],basis).flatten()
        else:
            augmented=torch.cat([old,x])
            target=torch.cat([residual.new_zeros(len(old)),residual])
            step=ridge(augmented,target)
            del augmented
        cost=float((old@step).square().sum()) if len(old) else 0.
        self.w.add_(step)
        after=init+x@self.w
        assert torch.isfinite(after).all()
        active=active.unique().long()
        z=x.index_select(1,columns(active,self.expert))
        capacity=(BLOCK-RESERVE)//(4*z.size(1))
        if self.name=="soft16":
            capacity=min(capacity,16)
        a,groups,ratio=compress(z,y,init+prior,after,capacity,self.name!="energy")
        self.blocks.append((active,a))
        saved=self.memory_bytes()
        assert saved+3*32<=CAP
        return dict(n=len(y),rank=len(a),maximum=capacity,active=len(active),groups=groups,
                    energy=ratio,drift_cost=cost,bytes=saved)


class ExactShared:
    def __init__(self,device="cuda"):
        self.w=torch.zeros(D_H,device=device)
        self.gram=torch.zeros(D_H,D_H,device=device)
        self.cross=torch.zeros_like(self.w)

    @torch.no_grad()
    def learn(self,x,rhs):
        self.gram.addmm_(x.T,x)
        self.cross.addmv_(x.T,rhs)
        system=self.gram.double()
        system.diagonal().add_(REG)
        self.w=torch.cholesky_solve(self.cross.double()[:,None],torch.linalg.cholesky(system)).float().flatten()
        assert torch.isfinite(self.w).all()
        saved=4*(self.gram.numel()+self.w.numel()+self.cross.numel())
        assert saved<CAP
        return dict(n=len(x),bytes=saved)
