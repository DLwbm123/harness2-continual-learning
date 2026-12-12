"""No corpus or real model. Check both vocabularies, exact credit, independent selectors and timing of feedback."""
from setup80 import ARMS,LIMITED
from online import Policy,request
from credit import individual,coupled
from counterfactual import program
import torch
import torch.nn.functional as F


def algebra(k,ng):
    x=F.normalize(torch.randn(28,13))
    z=F.normalize(torch.randn(47,13))
    old=torch.randint(k,(28,))
    new=torch.randint(k,(28,))
    new[:5]=old[:5]
    hist=torch.randint(4,(len(z),))
    maps=torch.stack([torch.randperm(k)%ng for _ in range(4)])
    receipts=torch.randint(ng,(len(z),))
    args=x,z,old,new,hist,maps,receipts,k,ng
    i,control,_=program(*args,0)
    for a,key in (("single","separate"),("scalar","scalar"),("joint","joint")):
        j,w=coupled(*args) if a=="joint" else individual(*args,a)
        assert torch.equal(i,j) and torch.allclose(w,control[key],atol=1.e-10,rtol=1.e-9)
    j,w=individual(x,z,old,new,hist,torch.zeros_like(maps),receipts,k,ng,"single")
    assert len(j)==len(i) and not w.any()


class Stub:
    def __init__(self,k):
        self.u=torch.eye(k)
        self.b=self.u
        self.calls=[]

    def forward(self,name,qs,edit=None):
        self.calls.append((name,list(qs)))
        h=torch.stack([torch.randn(len(self.u),generator=torch.Generator().manual_seed(i+1)) for i in qs])
        delta=edit(None,None,h) if edit is not None else 0.
        return (h,torch.zeros_like(h)),(h+delta).argmax(1).tolist()


def simulate(k,ng):
    job=Stub(k)
    policies={a:Policy(a) for a in ARMS}
    for t in range(4):
        job.calls=[]
        n=83
        ids=list(range(n))
        rows,close=request(job,policies,"b",t,ids,[i+1000 for i in ids])
        assert all(len(p.table)==t for p in policies.values())
        if t:
            assert len(job.calls)==2*len(LIMITED)+1
            for j,a in enumerate(LIMITED):
                tag,selected=job.calls[j+len(LIMITED)]
                assert tag=="b_"+a+"_extra"
                assert selected==[i for i,r in enumerate(rows) if r[0]&(1<<j)]
                assert len(selected)==n//5
                assert policies[a].bank is not policies["all"].bank
        else:
            assert len(job.calls)==2 and all(len(set(v[1:len(ARMS)+1]))==1 for v in rows)
        update=close(dict(table=(torch.randperm(k)%ng).tolist(),receipts=torch.randint(ng,(n,)).tolist()))
        assert update["all"]["retained"]==(t+1)*n
        for a in LIMITED:
            assert update[a]["retained"]==n+t*(n//5)
    assert update["single"]["proposed"] and update["joint"]["proposed"]


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(800)
    for args in [(77,11),(150,10)]:
        algebra(*args)
        simulate(*args)
    print("credit, invisibility, independent quotas and delayed updates passed with 77 and 150 actions")
