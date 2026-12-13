"""Carry only small cross-products between task-local counterfactual writers."""
from plan104 import K, G, ARMS, RESET
from read101 import ridge_map
import math
import torch
import torch.nn.functional as F

WIDTH=12


def standardized(v):
    x=v-v.mean(1,keepdim=True)
    return (x/x.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-6)).clamp(-8,8)


def name_scores(x,dictionary):
    center=dictionary.mean(0)
    names=F.normalize(dictionary-center)
    return standardized(F.normalize(x-center) @ names.T)


def blocks(x,mask,used,anchors,dates,dictionary):
    # Shapes are [support, class]. Derivatives have zero row sum.
    n=len(x)
    fit=F.one_hot(anchors,K).float()
    v=(x @ (ridge_map(x[used]) @ fit.double()).float())
    a=standardized(v)
    s=name_scores(x,dictionary)
    centred=F.normalize(x-x.mean(0))
    near=(centred @ centred.T).clamp_min(0.).square()
    near.masked_fill_(dates[:,None]==dates[None,:],0)
    extra=mask.float()/15.
    extra[used]=fit
    h=standardized(near @ extra)
    uniform=mask.float()/15.

    def soft(y):
        return y.masked_fill(~mask,-torch.inf).softmax(1)

    def hard(y):
        peak=y.masked_fill(~mask,-torch.inf).amax(1,keepdim=True)
        keep=(y==peak)&mask
        return keep.float()/keep.sum(1,keepdim=True)

    ns,na,nh=soft(s),soft(a),soft(h)
    top=hard(s)
    both=soft(s+a)
    init=(ns+both)*.5
    on=(v.masked_fill(~mask,-torch.inf).amax(1,keepdim=True)>0.).float()
    confident=(s.masked_fill(~mask,-torch.inf).amax(1,keepdim=True)>2).float()
    match=(a.masked_fill(~mask,-torch.inf).argmax(1)==top.argmax(1)).float()[:,None]*on
    d=torch.stack([ns-uniform,top-uniform,na-uniform,hard(a)-uniform,
                   nh-uniform,both-uniform,soft(s+h)-uniform,soft(a+h)-uniform,
                   (top-ns)*confident,(ns-uniform)*(1.-on),
                   (na-ns)*on,(top-uniform)*match])
    assert d.shape==(WIDTH,n,K)
    d[:,used]=0.
    static=torch.stack((init,top,ns))
    static[:,used]=fit
    return static.double(),d.double()


def statistics(scores,mask):
    # Each row belongs to a fresh table hidden from the earlier learner.
    rho=14./149.
    u=(mask.double()-rho)/(1.-rho)
    residual=u-scores[0]
    z=scores[1:].flatten(1)
    norm=24./len(mask)
    return (z @ z.T)*norm,(z @ residual.flatten())*norm


def evidence(scores,mask,key):
    g,b=statistics(scores,mask)
    generator=torch.Generator(device=mask.device).manual_seed(73000+int(key))
    ix=torch.randperm(len(mask),generator=generator,device=mask.device)
    _,null=statistics(scores,mask[ix])
    return g,torch.stack((b,null),1)


class Writer:
    def __init__(self,dictionary):
        self.dictionary=dictionary
        self.g=torch.zeros((WIDTH,WIDTH),dtype=torch.double,device=dictionary.device)
        self.b=self.g.new_zeros((WIDTH,2))
        self.saved=[]
        self.xs=[]
        self.live=None

    def open(self):
        self.current=[]
        self.ready=[]
        self.pending=None
        self.theta=torch.linalg.solve(self.g+torch.eye(WIDTH,device=self.g.device),self.b).T
        assert torch.isfinite(self.theta).all()
        return self.theta.tolist()

    def ask(self,packet,ids,priority):
        device=self.g.device
        idx=torch.tensor(ids,device=device)
        x=packet["short"]["x"][idx]
        positions={i:j for j,i in enumerate(ids)}
        pick=sorted(positions[i] for i in priority[:len(ids)//5])
        sel=torch.zeros(len(ids),device=device,dtype=torch.bool)
        sel[pick]=True
        prev=None if self.pending is None else x.double() @ self.pending
        # Fix current short decisions before this block's receipts.
        if self.live is None:
            pred=packet["short"]["y"][idx]
        else:
            pred=(x @ self.live).argmax(1)
        return (x,idx,sel,prev),dict(pick=pick,before=pred.tolist())

    def observe(self,packet,request,table,receipts):
        x,idx,sel,prev=request
        t=len(self.current)
        q=torch.as_tensor(table,device=x.device)
        r=torch.as_tensor(receipts,device=x.device)
        mask=q[None]==r[:,None]
        assert (mask.sum(1)==15).all()
        if prev is not None:
            self.ready.append(evidence(prev,mask,idx[0]))
        long=packet["long"]["v"][idx[sel]]
        anchor=long.masked_fill(~mask[sel],-torch.inf).argmax(1)
        self.current.append((x,mask,sel,anchor,torch.full_like(r,t)))
        s,ok,used,labels,dates=map(torch.cat,zip(*self.current))
        static,d=blocks(s,ok,used,labels,dates,self.dictionary)
        mat=ridge_map(s)
        self.pending=mat @ torch.cat((static[:1],d))
        adjusted=static[0]+(self.theta @ d.flatten(1)).reshape(2,len(s),K)
        targets=torch.stack((adjusted[0],static[0],adjusted[1],static[1],static[2]))
        xall=torch.cat(self.xs+[s])
        yall=torch.cat(self.saved+[targets],1)
        fitted=(ridge_map(xall) @ yall).float()
        reset=(mat @ targets[:len(RESET)]).float()
        self.live=fitted[0]
        assert torch.isfinite(fitted).all() and torch.isfinite(reset).all()
        if t==2:
            assert len(s)==128 and len(self.ready)==2
            for gram,rhs in self.ready:
                self.g+=gram
                self.b+=rhs
            self.xs.append(s)
            self.saved.append(targets)
        return fitted,reset
