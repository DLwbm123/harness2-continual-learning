"""A required field supplies one interval-censored onset. No user state is available here."""
from layout import stage,LEARN
import torch
from torch import nn
import torch.nn.functional as F
import sys
sys.path.insert(0,str(stage(60)))
from revision import Job,initial_scores,Offset,Moments


def posterior(values,allowed,ix):
    p=values[ix].double().sigmoid().clamp(.01,.99)
    survive=torch.cumprod(1.-p,1)
    first=p*F.pad(survive[:,:-1],(1,0),value=1.)*allowed
    return first/first.sum(1,keepdim=True).clamp_min(1.e-30)


def targets(spans,last,vl,vs):
    indices=[]
    earlier=[]
    count=[]
    for (left,right,width),row in zip(spans,last,strict=True):
        n=(right-left)//width
        assert len(row)==width and 1<=n<=8 and right==left+n*width
        for k,low in enumerate(row):
            assert type(low)==int and 0<=low<=n
            indices.append(list(range(left+k,right,width))+[0]*(8-n))
            earlier.append(low)
            count.append(n)
    device=vl.device
    ix=torch.tensor(indices,device=device)
    low=torch.tensor(earlier,device=device)[:,None]
    high=torch.tensor(count,device=device)[:,None]
    step=torch.arange(8,device=device)[None,:]
    seen=step<high
    possible=low<high
    ok=seen&(low<=step)
    total=ok.sum(1,keepdim=True)
    q=posterior(vl,ok,ix)
    options=dict(last=(step==high-1).double()*possible,early=(step==low).double()*possible,
                 uniform=ok.double()/total.clamp_min(1),prior=posterior(vl,seen&possible,ix),
                 self=posterior(vs,ok,ix),interval=q,uncensored=q)
    assert sorted(options)==sorted(LEARN)
    output={}
    ordered=ix[seen]
    assert len(ordered)==len(vl)==len(vs)
    assert torch.equal(ordered.sort().values,torch.arange(len(vl),device=device))
    for a,mass in options.items():
        assert float((mass.sum(1,keepdim=True)-possible.double()).abs().max())<1.e-8
        assert not mass.masked_select(~seen).any()
        survive=mass.flip(1).cumsum(1).flip(1) if a!="uncensored" else (seen&possible).double()
        f=torch.empty((len(vl),2),device=device,dtype=torch.double)
        f[ordered]=torch.stack((mass[seen],survive[seen]),1)
        y,s=f.unbind(1)
        output[a]=(y/s.clamp_min(1.e-30),s)
    return output,dict(keys=len(earlier),skipped=int((~possible).sum()),unasked=int((low==0).sum()),
                       certain=int((total==1).sum()),width_sum=int(total.sum()))


class Learner:
    def __init__(self,job):
        self.fit={a:Moments(job.u.shape[1],1,job.u.device) for a in LEARN}
        self.seen=0

    def predict(self,x,long,short):
        ans=dict(long=long,short=short)
        for k,stats in self.fit.items():
            ans[k]=(x@stats.w[:,0]<.5).long().tolist() if self.seen else short
        return ans

    def after(self,x,vl,vs,spans,receipts):
        teach,info=targets(spans,receipts,vl,vs)
        totals={}
        for a,st in self.fit.items():
            y,w=teach[a]
            st.add(x,y[:,None],w)
            st.fit(.01)
            totals[a]=float(w.sum())
        self.seen+=len(x)
        return dict(**info,weights=totals)


class Binary(Offset):
    def __init__(self,job,w):
        nn.Module.__init__(self)
        self.u,self.b=job.u,job.b
        self.w=w[:,0]
        self.top=[]

    def forward(self,ids,z,h):
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        gap=5.*(2*(F.normalize(h)@self.w)-1)
        self.top.extend((gap<0).long().tolist())
        wanted=torch.stack((gap/2,-gap/2),1)
        return (wanted*rms-h@self.u.T)@self.b
