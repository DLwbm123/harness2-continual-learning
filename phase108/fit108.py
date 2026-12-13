"""Only three whole-packet updates change future state. All prefix reads are temporary."""
from plan108 import K
from calibrate import blocks,ridge_map
import torch


def partial(w,base,request,table,receipts):
    x,idx,sel,_=request
    r=torch.tensor(receipts,device=x.device)
    mask=torch.tensor(table,device=x.device)[None]==r[:,None]
    assert (mask.sum(1)==15).all()
    anchor=base["long"]["v"][idx[sel]].masked_fill(~mask[sel],-torch.inf).argmax(1)
    rows=w.current+[(x,mask,sel,anchor,torch.full_like(r,len(w.current)))]
    s,ok,used,labels,dates=map(torch.cat,zip(*rows))
    static,d=blocks(s,ok,used,labels,dates,w.dictionary)
    targets=static[0]+(w.theta[:1]@d.flatten(1)).reshape(len(s),K)
    weights=(ridge_map(s)@torch.stack([targets,static[0]])).float()
    return s,weights


def read(w,base,part,end):
    req,act=w.ask(base,part["ids"],part["priority"])
    assert act["pick"]==list(range(4,len(part["ids"]),5))
    obs=(base,req,part["table"],part["receipts"])
    s,local=partial(w,*obs)
    if end:
        _,saved=w.observe(*obs)
        assert torch.allclose(local,saved[:2],atol=1.e-5,rtol=1.e-5)
        local=saved[:2]
    return s,local,act["pick"]
