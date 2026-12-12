import math
import torch
from panel import train,test,pairs,HERE,ARMS,FORMS
from core import Run,assign
from learning import solve,unit,offset


@torch.no_grad()
def main():
    run=Run(HERE)
    history=train()
    records=test()
    assert len(records)==len(history)==1536
    assert not {r.uid for r in history}&{r.uid for r in records}
    qs=[r.describe(i,"plain") for r in history for i in (0,1)]
    feats=run.encode(qs)
    x,initial=unit(feats,run.head)
    y=x.new_tensor([r.target(i) for r in history for i in (0,1)])
    b=math.log(9)*(2*y-1)-initial
    perm=pairs(history,540)
    run.info["unaltered"]=sum(i==j for i,j in enumerate(perm))
    assert torch.equal(y[1::2][perm],y[1::2])
    bank={"ordinary":solve(x,b),"shuffled":solve(x,b,perm),"paired":solve(x,b,range(len(history)))}
    del feats,x,b
    torch.save(bank,HERE/"state.pt")
    run.info["bytes"]=(HERE/"state.pt").stat().st_size
    bank=torch.load(HERE/"state.pt",map_location="cuda",weights_only=True)
    queries=[]
    rows=[]
    for r in records:
        for f in FORMS:
            for i in (0,1):
                rows.append(dict(uid=r.uid,form=f,version=i))
                queries.append(r.describe(i,f))
    assert len(queries)==6144
    for a in ARMS:
        block,z=run.collect(a,queries,None if a=="frozen" else offset(bank[a],run.head))
        assign(rows,a,z)
        del block
    run.finish(rows)


if __name__=="__main__":
    main()
