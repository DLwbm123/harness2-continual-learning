"""Estimate pair reliability from random queue coassignments. No task labels."""
from plan103 import BINS, K,G,ARMS
from read101 import ridge_map,fill,vote,credit
import torch
import torch.nn.functional as F


def ranks(x):
    n=len(x)
    z=F.normalize(x-x.mean(0))
    sim=z @ z.T
    sim.fill_diagonal_(-torch.inf)
    i,j=torch.triu_indices(n,n,1,device=x.device)
    v=sim[i,j]
    order=v.argsort(descending=True,stable=True)
    fractions=(torch.arange(len(i),device=x.device)+.5)/len(i)
    b=torch.bucketize(fractions,x.new_tensor(BINS))
    bucket=torch.zeros_like(sim,dtype=torch.long)
    bucket[i[order],j[order]]=b
    return sim,bucket+bucket.T,i,j


def evidence(x,receipt,seed):
    _,bins,i,j=ranks(x)
    g=torch.Generator(device=x.device).manual_seed(seed)
    shifted=receipt[torch.randperm(len(receipt),generator=g,device=x.device)]
    scores=torch.stack((torch.ones_like(i), (receipt[i]==receipt[j]).long(),
                        (shifted[i]==shifted[j]).long()))
    out=i.new_zeros((3,len(BINS)+1))
    return out.scatter_add_(1,bins[i,j].expand_as(scores),scores)


def rate(counts):
    rho=14./149.
    n,same=counts.double()
    p=((same-rho*n)/(1.-rho)+8./K)/(n+8)
    return p.clamp(0,.99).float()


def compatible(x,mask,used,dates,initial,old,now,seen):
    # Identical anchors and donor sets for all six policies.
    sim,bin_id,_,_=ranks(x)
    donors=used[None,:] | (dates[:,None]!=dates[None,:])
    top=sim.masked_fill(~donors,-torch.inf).topk(min(8,len(x)),dim=1)
    ids=top.indices
    fit=mask.float()
    fit[used]=F.one_hot(initial,K).float()
    allowed=fit[ids]
    width=allowed.sum(2)
    pooled=now[:2]+old[:2]
    null=now[:2]+old[[0,2]]
    rates=torch.stack((rate(pooled),rate(now[:2]),rate(null)))
    p=rates[:,bin_id.gather(1,ids)]*top.values.isfinite().float()[None]
    score=torch.log1p(K*p/(width[None]*(1.-p)))
    affinity=(score[...,None]*allowed[None]).sum(2)
    bonus,local,broken=affinity
    penalty=seen.float().log1p()
    logits=torch.stack((bonus-penalty,bonus,local-penalty,local,bonus-penalty.roll(37),broken-penalty))
    q=logits.masked_fill(~mask[None],-torch.inf).softmax(-1)
    q[:,used]=fit[used]
    assert torch.isfinite(q).all() and (q*~mask[None]).sum()==0.
    return q


class Protected:
    def __init__(self,device):
        self.counts=torch.zeros((3,len(BINS)+1),device=device,dtype=torch.long)
        self.seen=torch.zeros(K,dtype=torch.long,device=device)
        self.saved=[]
        self.xs=[]

    def open(self):
        self.blocks=[]
        self.now=torch.zeros_like(self.counts)

    def update(self,packet,proposal,table,receipts,finished):
        x,ix,sel=proposal
        r=torch.as_tensor(receipts,device=x.device)
        q=torch.as_tensor(table,device=x.device)
        mask=r[:,None]==q[None,:]
        self.now+=evidence(x,r,810000+int(ix[0]))
        self.blocks.append((x,ix,sel,mask,r,q,torch.full_like(r,len(self.blocks))))
        xx,ii,take,ok,obs,tables,age=zip(*self.blocks)
        s,i,used,masks,rec,dates=map(torch.cat,(xx,ii,take,ok,obs,age))
        idx=i[used]
        initial,edit=vote(packet["long"]["x"][idx],masks[used],packet["long"]["v"][idx],dates[used])
        targets=compatible(s,masks,used,dates,initial,self.counts,self.now,self.seen)
        mat=ridge_map(s[used])
        updated=credit(mat,s[~used],initial,edit,dates[~used],torch.stack(tables),rec[~used])
        safe=fill(s,masks,used,mat,updated)
        plain=fill(s,masks,used,mat,F.one_hot(initial,K).double())
        current=torch.cat((targets.double(),safe[None],plain[None]))
        # Share the normal equations, not the target matrices, between policies.
        xall=torch.cat(self.xs+[s])
        yall=torch.cat(self.saved+[current],1)
        output=(ridge_map(xall)@yall).float()
        assert len(output)==len(ARMS)-2 and torch.isfinite(output).all()
        if finished:
            assert len(self.blocks)==3 and len(s)==128
            self.counts+=self.now
            self.seen+=torch.bincount(initial,minlength=K)
            self.saved.append(current)
            self.xs.append(s)
        return output,dict(n=len(s),encountered=int((self.seen>0).sum()))
