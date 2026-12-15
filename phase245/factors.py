"""Rank-four training in active final experts and a one-row decision deployment."""
import math
import torch
import torch.nn.functional as F
import exact

def route(buffer,experts):
    main,skip,ids,z=[torch.stack([r[i] for r in buffer]).to("cuda") for i in range(4)]
    x=(ids.unsqueeze(-1)==experts).float().transpose(1,2)@z.float()
    return x,main,skip
def active(buf):
    hist=torch.bincount(torch.stack([r[2]for r in buf]).reshape(-1),minlength=128)
    return torch.argsort(hist,descending=True,stable=True)[:8].to("cuda")
def initial(seed=350):
    g=torch.Generator("cuda").manual_seed(seed)
    a=torch.randn((8,4,768),generator=g,device="cuda")/math.sqrt(768)
    b=torch.zeros((8,2048,4),device="cuda")
    return a,b
def effective(state,c):
    a,b=state
    return torch.einsum("h,ehr,eri->ei",c,b.double(),a.double())
def projected(row,c):
    return row.float().unsqueeze(1),(c/c.square().sum()).float()[None,:,None].expand(len(row),-1,-1)
def transform(x,ab):
    a,b=ab
    return torch.einsum("ner,ehr->nh",torch.einsum("nei,eri->ner",x,a),b)
def score(tables,state,head,deploy=False,prior=None):
    x,y,h=tables
    dy=transform(x,state)
    if prior is not None:dy=dy+torch.einsum("nei,ehi->nh",x,prior)
    if deploy:
        f=exact.fused(y.float()+dy,h,head)
        return f[:,0]-f[:,1]
    o=(y.float()+h.float()+dy)
    o=o*torch.rsqrt(o.square().mean(-1,keepdim=True)+1.e-6)
    return F.linear(o,head[0].float()*(head[1][0].float()-head[1][1].float()))
def subset(table,idx):
    return tuple(x[idx] for x in table)
def fit(start,head,batch,target,teaching=None,rate=.0005,prior=None,steps=3):
    # Reset moments at each block, as in the existing weak supervision path.
    a,b=[v.detach().clone().requires_grad_()for v in start]
    optim=torch.optim.AdamW([a,b],lr=rate,weight_decay=.01,foreach=False)
    for _ in range(steps):
        optim.zero_grad(set_to_none=True)
        score0=score(batch,(a,b),head,prior=prior)
        loss=F.binary_cross_entropy_with_logits(score0,target)
        if teaching is not None:
            tx,ty,frac=teaching
            other=score(tx,(a,b),head,prior=prior)
            loss=loss*(1.-frac)+frac*F.binary_cross_entropy_with_logits(other,ty)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a,b],1.,error_if_nonfinite=True)
        optim.step()
    return a.detach(),b.detach()
def repair(plain,lesson,neutral,c):
    wanted=effective(plain,c)+effective(lesson,c)-effective(neutral,c)
    h=tuple(a.double()+b.double()-d.double() for a,b,d in zip(plain,lesson,neutral))
    d=torch.einsum("h,ehr->er",c,h[1])
    offset=(wanted-effective(h,c)).unsqueeze(1)
    step=offset*d.unsqueeze(-1)/d.square().sum(1).view(-1,1,1).clamp_min(1.e-18)
    ratio=step.norm(dim=(1,2))/h[0].norm(dim=(1,2)).clamp_min(1.e-12)
    step=step*(.5/ratio.clamp_min(1.e-24)).clamp_max(1.)[:,None,None]
    state=(h[0]+step).float(),h[1].float()
    err=float((effective(state,c)-wanted).norm())
    assert math.isfinite(err)
    return state,dict(error=err,limited=int((ratio>.5).sum()))

def package(e,v):
    assert v.shape==(8,768) and torch.isfinite(v).all()
    return e.detach().cpu(),v.detach().float().cpu()

class Decision:
    def __init__(self,m,saved):
        self.m=m
        self.e=saved[0].cuda()
        self.state=projected(saved[1].cuda(),m.axis)
    def adapter(self,ids,z):
        x=(ids.unsqueeze(-1)==self.e).float().transpose(1,2)@z.float()
        return transform(x,self.state)
    @torch.no_grad()
    def predict(self,prompts):
        return score(route(self.m.features(prompts),self.e),self.state,self.m.head,True)
    def __call__(self,m,prompts):
        assert m is self.m
        return (self.predict(prompts)>0).tolist()
    def verify(self,prompts):
        frozen=self.predict(prompts).cpu()
        live=self.m.native(prompts,self.adapter)
        margin=torch.tensor([p[4] for p in live])
        decisions=torch.tensor([p[5]for p in live])
        recompute=score(route(live,self.e),self.state,self.m.head,True).cpu()
        return dict(n=len(live),argmax=int(((frozen>0)!=decisions.bool()).sum()),
                    sign=int(((frozen>0)!=(margin>0)).sum()),max_error=float((frozen-margin).abs().max()),
                    same_sign=int(((recompute>0)!=(margin>0)).sum()),
                    same_error=float((recompute-margin).abs().max()))

def logits(m,prompts):
    return torch.tensor([r[4]for r in m.features(prompts)],device="cuda")
