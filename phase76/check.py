"""Tiny CPU-only fixture. The same routed intercept must run online and in terminal projection."""
from decoder import Selected,choose,Loop,support,last_word,BATCH
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F


class Norm(nn.Module):
    def forward(self,x,skip):
        h=x+skip
        return h*(h.square().mean(-1,keepdim=True)+1e-6).rsqrt(),skip


def test():
    torch.set_num_threads(2)
    torch.manual_seed(761)
    d=88
    eye=torch.eye(d)[:77]
    model=SimpleNamespace(options=list(reversed(range(77))),norm=Norm(),head=(None,eye))
    job=SimpleNamespace(u=eye,b=eye,model=model)
    loop=Loop()
    for t in range(4):
        y=torch.randint(0,3,(73,))+(16 if t==1 else 0)
        main=torch.randn(len(y),d)
        skip=torch.randn_like(main)
        h=main+skip
        x=F.normalize(h)
        v=h@eye.T/(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        raw=dict(y=y,main=main,skip=skip,x=x,v=v)
        result,adapter,diff=choose(job,loop,raw)
        if t:
            assert isinstance(adapter,Selected)
            pieces=[]
            for a,b in zip(main.split(BATCH),skip.split(BATCH),strict=True):
                pieces.append(last_word(job,a,b,adapter(None,None,a+b)))
            got=torch.where(result[:,-4]>=0,torch.cat(pieces),y)
            assert torch.equal(got,result[:,9]) and adapter.i==len(y)
            if t>=2:
                assert (result[:,-4]>=0).sum()>32
        else:
            assert adapter is None and torch.equal(result[:,9],y)
        m=support((y//7).tolist(),[i//7 for i in range(77)],"cpu")
        loop.after(x,v,y,m)
    print("selection, chunks, branch alignment, active and inactive rows checked")


if __name__=="__main__":
    test()
