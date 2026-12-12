"""A held-fold change may alter its evaluation, never its own teachers or updates."""
from plan77 import measure,policy,groups,random
from regret import models,paired,crossfit
import torch
import torch.nn.functional as F


def test():
    torch.manual_seed(77)
    torch.set_num_threads(2)
    blocks=[]
    for step in range(3):
        n=64
        m=torch.rand(n,77).topk(7,dim=1).indices
        b=dict(fold=torch.arange(n)%4,long=F.normalize(torch.randn(n,24)),
               short=F.normalize(torch.randn(n,24)),scores=torch.randn(n,77),
               mask=torch.zeros(n,77,dtype=torch.bool).scatter_(1,m,True))
        blocks.append(b)
    w,q,stats=crossfit(blocks)
    assert q==policy(stats)
    old=models(blocks,0)
    for b in blocks:
        active=b["fold"]==0
        b["mask"][active]=b["mask"][active].roll(3,1)
        for a in ("long","short","scores"):
            b[a][active]*=-1.
    new=models(blocks,0)
    assert all(torch.equal(old[k],new[k]) for k in new)
    heard=measure([[(True,False)]*200+[(False,True)]*800])
    neutral=measure([[(True,True)]*1000])
    rates=policy(dict(held=heard,inside=neutral))
    assert rates["paired"]==4 and rates["reuse"]==0
    ids=groups(list(range(77)),rates,random.Random(770))
    assert ids["paired"]==list(range(15)) and len(ids["random"])==15
    print("withheld records cannot change fitted model or teacher. Joint accounting checked.")


if __name__=="__main__":
    test()
